"""Extract frozen road features and train a controlled visual connection head."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as functional

from calibrate_connections import probability_metrics, read_records, select_risk_threshold
from dataset import RoadDataset, collect_image_mask_pairs, select_pairs_from_list
from device import select_device
from model import SegRoad
from predicted_endpoint_benchmark import labeled_candidates, predicted_pairs
from train import set_seed


SCALARS = ("endpoint_score", "line_mean", "distance", "minimum_alignment",
           "minimum_trace_steps", "pcs_line_mean", "route_grid")


class VisualConnectionHead(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(feature_count, 128), nn.GELU(),
                                    nn.Dropout(.1), nn.Linear(128, 1))

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def pooled_features(feature_map, records, image_shape):
    starts = np.array([[row["start_row"], row["start_column"]] for row in records], dtype=np.float32)
    ends = np.array([[row["end_row"], row["end_column"]] for row in records], dtype=np.float32)
    fraction = np.linspace(0, 1, 16, dtype=np.float32)
    along_line = starts[:, None, :] + fraction[None, :, None] * (ends - starts)[:, None, :]
    points = np.concatenate((starts[:, None], ends[:, None], along_line), axis=1)
    grid = torch.tensor(points[..., ::-1].copy(), device=feature_map.device)
    height, width = image_shape
    grid = 2 * (grid + .5) / torch.tensor([width, height], device=feature_map.device) - 1
    sampled = functional.grid_sample(feature_map, grid.unsqueeze(0), align_corners=False,
                                     mode="bilinear", padding_mode="border")[0].permute(1, 2, 0)
    visual = torch.cat(((sampled[:, 0] + sampled[:, 1]) / 2,
                        torch.abs(sampled[:, 0] - sampled[:, 1]), sampled[:, 2:].mean(dim=1)), dim=1)
    scalars = np.array([[row[name] for name in SCALARS] for row in records], dtype=np.float32)
    scalars[:, 2] /= 160
    scalars[:, 4] /= 16
    return np.concatenate((visual.cpu().numpy(), scalars), axis=1)


def extract_features(args):
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = select_device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = SegRoad(model_size="s").to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    captured = {}

    def capture(module, inputs, feature_map):
        captured["features"] = feature_map.detach()

    handle = model.decoder.fusion_conv.register_forward_hook(capture)
    generator = np.random.default_rng(42)
    manifest = {"checkpoint": args.checkpoint,
                "sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                "visual_layout": "endpoint mean, endpoint absolute difference, 16-point straight-line mean",
                "scalar_columns": SCALARS, "splits": {}}
    with torch.no_grad():
        for split in ("train", "valid", "test"):
            root = Path(args.training_tiles) if split == "train" else Path("data/mass_roads_tiles")
            pairs = select_pairs_from_list(collect_image_mask_pairs(root / "images", root / "masks"),
                                          root / "splits" / f"{split}.txt")
            dataset = RoadDataset(pairs, augment=False)
            fixed = {}
            if split != "train":
                for row in read_records(Path(args.candidate_dir) / f"{split}_pairs.csv"):
                    fixed.setdefault(row["tile"], []).append(row)
            features, rows = [], []
            for index in range(len(dataset)):
                image, mask, _ = dataset[index]
                segmentation, pcs = model(torch.from_numpy(image).unsqueeze(0).to(device))
                tile = dataset.pairs[index][0].stem
                if split == "train":
                    probability = torch.sigmoid(segmentation)[0, 0].cpu().numpy()
                    candidates = predicted_pairs(probability, generator)
                    records = labeled_candidates(probability, torch.sigmoid(pcs)[0].cpu().numpy(), mask[0] >= .5, candidates)
                else:
                    records = fixed.get(tile, [])
                if records:
                    features.append(pooled_features(captured["features"], records, mask.shape[-2:]))
                    for row in records:
                        rows.append({**row, "tile": tile, "source": tile.rsplit("_y", 1)[0]})
                if (index + 1) % 25 == 0:
                    print(f"{split}: {index + 1}/{len(dataset)} tiles, {len(rows)} pairs", flush=True)
            if not features:
                raise ValueError(f"No visual candidates in {split}")
            cache_path = output / f"{split}_features.npz"
            temporary = cache_path.with_suffix(".npz.part")
            with temporary.open("wb") as stream:
                np.savez_compressed(
                    stream, features=np.concatenate(features).astype(np.float32),
                    labels=np.array([row["label"] for row in rows], dtype=np.int64),
                    tiles=np.array([row["tile"] for row in rows]), sources=np.array([row["source"] for row in rows]),
                    coordinates=np.array([[row[name] for name in ("start_row", "start_column", "end_row", "end_column")]
                                          for row in rows], dtype=np.int64),
                    pred_connected=np.array([row["pred_connected"] for row in rows], dtype=bool),
                )
            temporary.replace(cache_path)
            manifest["splits"][split] = {"tiles": len(dataset), "pairs": len(rows),
                                         "positive_fraction": float(np.mean([row["label"] for row in rows]))}
    handle.remove()
    (output / "feature_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_cache(path):
    with np.load(path, allow_pickle=False) as cache:
        return {name: cache[name] for name in cache.files}


def train_heads(args):
    root = Path(args.output_dir)
    data = {split: load_cache(root / f"{split}_features.npz") for split in ("train", "valid", "test")}
    training_sources = set(data["train"]["sources"])
    encoder_sources = set(Path("data/mass_roads_256/splits/train.txt").read_text().split())
    if training_sources & encoder_sources:
        raise ValueError("Connection-head source images must be unseen by the frozen segmenter")
    sources = sorted(Path("data/mass_roads_probe/splits/valid.txt").read_text().split())
    sources = list(np.random.default_rng(42).permutation(sources))
    validation_sources, calibration_sources = sources[:7], sources[7:]
    validation_indices = np.isin(data["valid"]["sources"], validation_sources)
    calibration_indices = np.isin(data["valid"]["sources"], calibration_sources)
    scaler = StandardScaler().fit(data["train"]["features"])
    scaled = {split: scaler.transform(values["features"]).astype(np.float32) for split, values in data.items()}
    labels = {split: values["labels"] for split, values in data.items()}
    for cohort in (labels["train"], labels["valid"][validation_indices], labels["valid"][calibration_indices]):
        if len(np.unique(cohort)) != 2:
            raise ValueError("Head fitting, validation and calibration require both label classes")
    device = select_device("cuda")
    results = []
    probability_rows = []
    history = []
    loss_function = nn.BCEWithLogitsLoss()
    for seed in (42, 43, 44):
        for condition in ("scalar_route", "visual_no_route", "visual_route"):
            route_enabled = condition != "visual_no_route"
            visual_enabled = condition != "scalar_route"
            set_seed(seed)
            name = f"seed_{seed}_{condition}"
            tensors = {split: torch.tensor(values, device=device) for split, values in scaled.items()}
            if not visual_enabled:
                for values in tensors.values():
                    values[:, :-len(SCALARS)] = 0
            if not route_enabled:
                for values in tensors.values():
                    values[:, -1] = 0
            target = torch.tensor(labels["train"], dtype=torch.float32, device=device)
            model = VisualConnectionHead(tensors["train"].shape[1]).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
            best_ap, best_epoch, stale = -1.0, 0, 0
            best_state = None
            validation_tensor = tensors["valid"][torch.tensor(validation_indices, device=device)]
            for epoch in range(1, 41):
                model.train()
                order = torch.randperm(len(target), device=device)
                loss_sum = 0.0
                for batch in order.split(256):
                    logits = model(tensors["train"][batch])
                    loss = loss_function(logits, target[batch])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.item() * len(batch)
                model.eval()
                with torch.no_grad():
                    probability = torch.sigmoid(model(validation_tensor)).cpu().numpy()
                average_precision = float(average_precision_score(labels["valid"][validation_indices], probability))
                history.append({"run": name, "epoch": epoch, "train_loss": loss_sum / len(target),
                                "validation_ap": average_precision})
                if average_precision > best_ap:
                    best_ap, best_epoch, stale = average_precision, epoch, 0
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                else:
                    stale += 1
                if stale >= 5:
                    break
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                calibration_logits = model(tensors["valid"]).cpu().numpy()[calibration_indices]
                test_logits = model(tensors["test"]).cpu().numpy()
            calibrator = LogisticRegression(C=1000, max_iter=1000, random_state=42)
            calibrator.fit(calibration_logits.reshape(-1, 1), labels["valid"][calibration_indices])
            calibrated = calibrator.predict_proba(calibration_logits.reshape(-1, 1))[:, 1]
            calibration_disconnected = ~data["valid"]["pred_connected"][calibration_indices]
            chosen = select_risk_threshold(labels["valid"][calibration_indices][calibration_disconnected],
                                           calibrated[calibration_disconnected])
            lock = {"run": name, "condition": condition, "seed": seed, "best_epoch": best_epoch,
                    "validation_ap": best_ap, "calibration_risk": chosen,
                    "validation_sources": validation_sources, "calibration_sources": calibration_sources,
                    "calibration_coefficient": calibrator.coef_.tolist(),
                    "calibration_intercept": calibrator.intercept_.tolist()}
            (root / f"{name}_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
            probability = calibrator.predict_proba(test_logits.reshape(-1, 1))[:, 1]
            accepted = (~data["test"]["pred_connected"] & (probability >= chosen["threshold"])) if chosen else np.zeros(len(probability), dtype=bool)
            result = {"run": name, "condition": condition, "seed": seed,
                      "visual_enabled": visual_enabled, "route_enabled": route_enabled, "best_epoch": best_epoch,
                      "validation_ap": best_ap, "test": probability_metrics(labels["test"], probability),
                      "uncalibrated_test": probability_metrics(labels["test"], torch.sigmoid(torch.from_numpy(test_logits)).numpy()),
                      "calibration_risk": chosen, "test_accepted": int(accepted.sum()),
                      "test_false_fraction": float(1 - labels["test"][accepted].mean()) if accepted.any() else None}
            results.append(result)
            torch.save({"model": best_state, "seed": seed, "route_enabled": route_enabled, "visual_enabled": visual_enabled,
                        "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(),
                        "calibration_coefficient": calibrator.coef_.tolist(),
                        "calibration_intercept": calibrator.intercept_.tolist()}, root / f"{name}.pt")
            for index, value in enumerate(probability):
                probability_rows.append({"run": name, "tile": data["test"]["tiles"][index],
                                         "source": data["test"]["sources"][index],
                                         "pair_index": index, "label": int(labels["test"][index]),
                                         "pred_connected": int(data["test"]["pred_connected"][index]),
                                         "probability": float(value)})
            print(f"{name}: AP={result['test']['average_precision']:.4f}, risk={chosen}", flush=True)
    for filename, rows in (("training_history.csv", history), ("test_probabilities.csv", probability_rows)):
        with (root / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {"validation_sources": validation_sources, "calibration_sources": calibration_sources,
               "training_source_count": len(training_sources), "feature_count": scaled["train"].shape[1],
               "control": "Same architecture, data and initialization seed; disabled visual or route columns are zero",
               "results": results}
    (root / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("extract", "train"))
    parser.add_argument("--checkpoint", default="runs/mass_roads/expanded_256/best.pt")
    parser.add_argument("--training-tiles", default="data/mass_roads_connection_tiles")
    parser.add_argument("--candidate-dir", default="runs/mass_roads/expanded_256/actual_candidates")
    parser.add_argument("--output-dir", default="runs/mass_roads/visual_connection_head")
    args = parser.parse_args()
    if args.mode == "extract":
        extract_features(args)
    else:
        train_heads(args)


if __name__ == "__main__":
    main()

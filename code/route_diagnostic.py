"""Diagnose local mask connectivity using privileged ground-truth skeleton points."""

import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score
from skimage.draw import line
from skimage.morphology import skeletonize
import torch

from dataset import RoadDataset, collect_image_mask_pairs, select_pairs_from_list
from device import select_device
from model import SegRoad


STRUCTURE = np.ones((3, 3), dtype=np.uint8)


def paired_bootstrap(records, repeats=500, comparisons=None):
    """Resample source images together so their tiles and pairs stay clustered."""
    if comparisons is None:
        comparisons = {"route_minus_endpoint": ("route_grid", "endpoint_score"),
                       "route_minus_line": ("route_grid", "line_mean")}
    sources = {}
    for index, record in enumerate(records):
        source = record["tile"].rsplit("_y", 1)[0]
        sources.setdefault(source, []).append(index)
    groups = list(sources.values())
    labels = np.array([row["label"] for row in records], dtype=int)
    score_names = {name for pair in comparisons.values() for name in pair}
    scores = {name: np.array([row[name] for row in records], dtype=float)
              for name in score_names}
    differences = {name: [] for name in comparisons}
    generator = np.random.default_rng(2026)
    for _ in range(repeats):
        selected = np.concatenate([groups[index] for index in generator.integers(len(groups), size=len(groups))])
        if len(np.unique(labels[selected])) < 2:
            continue
        average_precision = {
            name: average_precision_score(labels[selected], values[selected])
            for name, values in scores.items()
        }
        for name, (first, second) in comparisons.items():
            differences[name].append(average_precision[first] - average_precision[second])
    return {"source_images": len(groups), "repeats": repeats,
            "ap_difference_95_percentile_intervals": {
                name: np.quantile(values, (.025, .975)).tolist()
                for name, values in differences.items()
            }}


def sample_pairs(target, generator, per_class=16):
    components, _ = ndimage.label(target, structure=STRUCTURE)
    coordinates = np.argwhere(skeletonize(target))
    if len(coordinates) < 2:
        return []
    groups = {0: [], 1: []}
    seen = set()
    candidates = generator.integers(len(coordinates), size=(4000, 2))
    for first, second in candidates:
        if first == second:
            continue
        key = tuple(sorted((int(first), int(second))))
        if key in seen:
            continue
        seen.add(key)
        start, end = coordinates[first], coordinates[second]
        squared_distance = int(np.square(start - end).sum())
        if not 32 ** 2 <= squared_distance <= 160 ** 2:
            continue
        label = int(components[tuple(start)] == components[tuple(end)])
        if len(groups[label]) < per_class:
            groups[label].append((tuple(start), tuple(end), label))
        if all(len(group) == per_class for group in groups.values()):
            break
    return groups[0] + groups[1]


def score_pairs(probability, pairs):
    records = []
    for start, end, label in pairs:
        endpoint = min(float(probability[start]), float(probability[end]))
        rows, columns = line(*start, *end)
        records.append({
            "start_row": int(start[0]), "start_column": int(start[1]),
            "end_row": int(end[0]), "end_column": int(end[1]),
            "label": label, "endpoint_score": endpoint,
            "endpoint_grid": np.floor(endpoint * 20 + 1e-6) / 20,
            "line_mean": float(probability[rows, columns].mean()), "route_grid": 0.0,
        })
    for threshold in np.arange(1, 21) / 20:
        components, _ = ndimage.label(probability >= threshold, structure=STRUCTURE)
        for record, (start, end, _) in zip(records, pairs):
            if components[start] and components[start] == components[end]:
                record["route_grid"] = float(threshold)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="data/mass_roads_tiles")
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    root = Path(args.data_dir)
    pairs = select_pairs_from_list(
        collect_image_mask_pairs(root / "images", root / "masks"),
        root / "splits" / f"{args.split}.txt",
    )
    if args.samples <= 0:
        raise ValueError("samples must be positive")
    selected = sorted(random.Random(42).sample(range(len(pairs)), min(args.samples, len(pairs))))
    dataset = RoadDataset([pairs[index] for index in selected], augment=False)
    device = select_device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = SegRoad(model_size="s").to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    records = []
    generator = np.random.default_rng(42)
    with torch.no_grad():
        for index in range(len(dataset)):
            image, mask, _ = dataset[index]
            target = mask[0] >= 0.5
            endpoint_pairs = sample_pairs(target, generator)
            output, _ = model(torch.from_numpy(image).unsqueeze(0).to(device))
            probability = torch.sigmoid(output)[0, 0].cpu().numpy()
            for record in score_pairs(probability, endpoint_pairs):
                record["tile"] = dataset.pairs[index][0].stem
                records.append(record)
            print(f"tile {index + 1}/{len(dataset)}, pairs {len(records)}", flush=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not records or len({row['label'] for row in records}) != 2:
        raise ValueError("The diagnostic needs both positive and negative pairs")
    with (output / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    labels = np.array([row["label"] for row in records])
    summary = {"checkpoint": args.checkpoint, "split": args.split,
               "tiles": len(dataset), "pairs": len(records),
               "positive_fraction": float(labels.mean()),
               "protocol": "GT skeleton control points (not degree-one endpoints), 8-neighbor local mask connectivity; diagnostic only",
               "scores": {}}
    for name in ("endpoint_score", "endpoint_grid", "line_mean", "route_grid"):
        scores = np.array([row[name] for row in records])
        summary["scores"][name] = {
            "average_precision": float(average_precision_score(labels, scores)),
            "roc_auc": float(roc_auc_score(labels, scores)),
        }
    summary["bootstrap"] = paired_bootstrap(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

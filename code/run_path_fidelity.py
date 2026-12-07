"""Run the predeclared validation-only path geometry audit and retain paths."""

import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
from skimage.draw import line
import torch

from dataset import RoadDataset, collect_image_mask_pairs, select_pairs_from_list
from model import SegRoad
from path_fidelity import local_widest_shortest_path, path_geometry
from predicted_endpoint_benchmark import predicted_pairs, reference_labels


MODEL_SHA = "852b8c9f73b162fab98247cd505d5a4df5cb682d55ea0a2d97a5c4ea1423c288"


def summarize(records):
    output = {}
    for method in ("straight", "local_widest_shortest"):
        rows = [r for r in records if r["method"] == method]
        cohorts = {}
        for name, group in (("all", rows), ("mask_reachable", [r for r in rows if r["mask_reachable"]]),
                            ("mask_reachable_predicted_disconnected", [r for r in rows if r["mask_reachable"] and not r["predicted_connected"]])):
            valid = [r for r in group if r["interior_support_fraction"] is not None]
            cohorts[name] = {"paths": len(group), "defined_interiors": len(valid),
                             "interior_support_below_90_percent": sum(r["interior_support_fraction"] < .9 for r in valid),
                             "mean_interior_support": float(np.mean([r["interior_support_fraction"] for r in valid])) if valid else None,
                             "supported_interior_points": sum(r["interior_supported_points"] for r in valid),
                             "interior_points": sum(r["interior_points"] for r in valid)}
        output[method] = cohorts
    return output


def main():
    started = time.monotonic()
    torch.set_num_threads(2)
    run = Path("runs/full_model_path_fidelity")
    output = Path("experiments/results/2026-12-07/path_fidelity")
    run.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    root = Path("data/mass_roads_tiles")
    checkpoint = Path("runs/mass_roads/full_1108/stage_2/best.pt")
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == MODEL_SHA
    pairs = select_pairs_from_list(collect_image_mask_pairs(root / "images", root / "masks"), root / "splits/valid.txt")
    assert len(pairs) == 126
    dataset = RoadDataset(pairs, augment=False)
    model = SegRoad(model_size="s").to("cuda")
    model.load_state_dict(torch.load(checkpoint, map_location="cuda")["model"])
    model.eval()
    generator = np.random.default_rng(42)
    records = []
    with (run / "paths.jsonl").open("w", encoding="utf-8") as paths:
        for index in range(len(dataset)):
            if time.monotonic() - started > 1800:
                raise TimeoutError("Declared 30-minute limit exceeded; incomplete run")
            image, mask, _ = dataset[index]
            target = mask[0] >= .5
            distances = ndimage.distance_transform_edt(~target) if target.any() else np.full(target.shape, np.inf)
            with torch.inference_mode():
                logits, _ = model(torch.from_numpy(image).unsqueeze(0).to("cuda"))
                probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
            tile = dataset.pairs[index][0].stem
            candidates = predicted_pairs(probability, generator, maximum=16)
            truth = reference_labels(target, candidates)[8]
            components, _ = ndimage.label(probability >= .7, structure=np.ones((3, 3)))
            np.savez_compressed(run / f"{tile}.npz", probability=probability, target=target)
            for pair_index, ((start, end), (reachable, first_match, second_match)) in enumerate(zip(candidates, truth)):
                if time.monotonic() - started > 1800:
                    raise TimeoutError("Declared path time limit exceeded")
                route, score, box = local_widest_shortest_path(probability, start, end)
                straight = np.array(line(*start, *end)).T
                for method, path in (("straight", straight), ("local_widest_shortest", route)):
                    record = {"tile": tile, "source": tile.rsplit("_y", 1)[0], "pair_index": pair_index,
                              "method": method, "start_row": int(start[0]), "start_column": int(start[1]),
                              "end_row": int(end[0]), "end_column": int(end[1]),
                              "mask_reachable": int(reachable), "start_matched_8px": int(first_match),
                              "end_matched_8px": int(second_match),
                              "predicted_connected": int(bool(components[start]) and components[start] == components[end]),
                              "local_bottleneck_score": score, "path_min_score": float(probability[tuple(path.T)].min()),
                              **path_geometry(path, target, distances=distances)}
                    records.append(record)
                    paths.write(json.dumps({"tile": tile, "pair_index": pair_index, "method": method,
                                            "roi_tlbr": box, "path_rc": path.tolist()}, allow_nan=False) + "\n")
            (run / "progress.json").write_text(json.dumps({"completed_tiles": index + 1, "paths": len(records), "complete": False}))
            print(f"{index + 1}/126 tiles; {len(records) // 2} candidate pairs; {time.monotonic() - started:.1f}s", flush=True)
    with (output / "per_path.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    sources = sorted({r["source"] for r in records})
    summary = {"complete": True, "checkpoint_sha256": MODEL_SHA, "split": "validation_development_only",
               "tiles": 126, "sources_with_candidates": len(sources), "candidate_pairs": len(records) // 2,
               "plan_sha256_lf": hashlib.sha256(Path("experiments/2026-12-07_path_fidelity_plan.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
               "paths_cache_sha256": hashlib.sha256((run / "paths.jsonl").read_bytes()).hexdigest(),
               "scope": "Mask-geometry proxy, not vector-edge truth, calibrated risk or actual repair", "methods": summarize(records),
               "wall_seconds": time.monotonic() - started}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    by_source = [{"source": source, "methods": summarize([r for r in records if r["source"] == source])} for source in sources]
    (output / "per_source.json").write_text(json.dumps(by_source, indent=2), encoding="utf-8")
    (run / "progress.json").write_text(json.dumps({"completed_tiles": 126, "paths": len(records), "complete": True}))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

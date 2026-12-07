"""Replay saved paths and run the declared source-clustered development analysis."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.metrics import average_precision_score

from path_fidelity import path_geometry


def main():
    output = Path("experiments/results/2026-12-07/path_fidelity")
    run = Path("runs/full_model_path_fidelity")
    summary = json.loads((output / "summary.json").read_text())
    assert hashlib.sha256((run / "paths.jsonl").read_bytes()).hexdigest() == summary["paths_cache_sha256"]
    with (output / "per_path.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    paths = [json.loads(line) for line in (run / "paths.jsonl").read_text().splitlines()]
    assert len(records) == len(paths) == summary["candidate_pairs"] * 2
    current_tile = None
    features, examples = [], []
    for record, saved in zip(records, paths):
        assert (record["tile"], int(record["pair_index"]), record["method"]) == (saved["tile"], saved["pair_index"], saved["method"])
        if record["tile"] != current_tile:
            current_tile = record["tile"]
            with np.load(run / f"{current_tile}.npz", allow_pickle=False) as data:
                probability, target = data["probability"], data["target"]
            distances = ndimage.distance_transform_edt(~target) if target.any() else np.full(target.shape, np.inf)
        path = np.array(saved["path_rc"], dtype=np.int32)
        assert tuple(path[0]) == (int(record["start_row"]), int(record["start_column"]))
        assert tuple(path[-1]) == (int(record["end_row"]), int(record["end_column"]))
        assert np.all(np.max(np.abs(np.diff(path, axis=0)), axis=1) <= 1)
        geometry = path_geometry(path, target, distances=distances)
        for key, value in geometry.items():
            if value is None:
                assert record[key] == ""
            else:
                assert abs(float(record[key]) - value) < 1e-10, (current_tile, key)
        assert abs(float(probability[tuple(path.T)].min()) - float(record["path_min_score"])) < 1e-12
        if record["method"] == "straight":
            straight = path
            straight_geometry = geometry
            straight_record = record
            continue
        assert record["pair_index"] == straight_record["pair_index"] and record["tile"] == straight_record["tile"]
        top, left, bottom, right = saved["roi_tlbr"]
        assert np.all((path >= [top, left]) & (path < [bottom, right]))
        assert float(record["path_min_score"]) == float(record["local_bottleneck_score"])
        item = {"tile": current_tile, "source": record["source"], "pair_index": int(record["pair_index"]),
                "mask_reachable": int(record["mask_reachable"]),
                "geometry_proxy90": int(int(record["start_matched_8px"]) and int(record["end_matched_8px"])
                                         and geometry["interior_support_fraction"] is not None and geometry["interior_support_fraction"] >= .9),
                "endpoint_min": min(float(probability[tuple(path[0])]), float(probability[tuple(path[-1])])),
                "straight_mean": float(probability[tuple(straight.T)].mean()),
                "local_bottleneck": float(record["local_bottleneck_score"]),
                "route_mean": float(probability[tuple(path.T)].mean()),
                "straight_support": straight_geometry["interior_support_fraction"],
                "route_support": geometry["interior_support_fraction"]}
        features.append(item)
        if len(examples) < 3 and item["mask_reachable"] and item["route_support"] < .9:
            examples.append((item, straight.copy(), path.copy(), target.copy()))
    scores = ("endpoint_min", "straight_mean", "local_bottleneck", "route_mean")
    metrics = {}
    for target_name in ("mask_reachable", "geometry_proxy90"):
        labels = np.array([r[target_name] for r in features])
        metrics[target_name] = {"positive": int(labels.sum()), "total": len(labels),
                                "positive_fraction": float(labels.mean()),
                                "average_precision": {score: float(average_precision_score(labels, [r[score] for r in features]))
                                                      for score in scores} if len(np.unique(labels)) == 2 else None}
    source_names = sorted({r["source"] for r in features})
    groups = [np.array([i for i, r in enumerate(features) if r["source"] == source]) for source in source_names]
    labels = np.array([r["geometry_proxy90"] for r in features])
    reach = np.array([bool(r["mask_reachable"]) for r in features])
    values = {score: np.array([r[score] for r in features]) for score in scores}
    support_difference = np.array([r["route_support"] - r["straight_support"] for r in features])
    intervals = {"bottleneck_minus_straight_AP_on_geometry_proxy": [], "route_mean_minus_straight_AP_on_geometry_proxy": [],
                 "route_minus_straight_support_on_mask_reachable": []}
    generator = np.random.default_rng(2026)
    for _ in range(500):
        selected = np.concatenate([groups[i] for i in generator.integers(len(groups), size=len(groups))])
        if len(np.unique(labels[selected])) == 2:
            aps = {score: average_precision_score(labels[selected], values[score][selected]) for score in scores}
            intervals["bottleneck_minus_straight_AP_on_geometry_proxy"].append(aps["local_bottleneck"] - aps["straight_mean"])
            intervals["route_mean_minus_straight_AP_on_geometry_proxy"].append(aps["route_mean"] - aps["straight_mean"])
        supported = selected[reach[selected]]
        if len(supported):
            intervals["route_minus_straight_support_on_mask_reachable"].append(float(support_difference[supported].mean()))
    analysis = {"scope": "Post-hoc validation development analysis; geometry proxy is not edge truth or risk guarantee",
                "model_sha256": summary["checkpoint_sha256"], "replayed_paths": len(paths), "sources": len(groups),
                "targets": metrics,
                "paired_mean_support_difference_on_reachable": float(support_difference[reach].mean()),
                "source_bootstrap": {key: {"valid_repeats": len(value), "interval_95_percentile": np.quantile(value, [.025, .975]).tolist()}
                                     for key, value in intervals.items()},
                "analysis_plan_sha256_lf": hashlib.sha256(Path("experiments/2026-12-07_path_analysis_plan.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                "examples": [{"tile": item["tile"], "pair_index": item["pair_index"]} for item, *_ in examples]}
    (output / "analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    with (output / "per_candidate_features.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(features[0]))
        writer.writeheader()
        writer.writerows(features)
    os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/matplotlib-cache").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(examples), 2, figsize=(10, 5 * len(examples)), layout="constrained", squeeze=False)
    for index, (item, straight, route, target) in enumerate(examples):
        with Image.open(Path("data/mass_roads_tiles/images") / f"{item['tile']}.png") as image:
            rgb = image.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        axes[index, 0].imshow(rgb)
        axes[index, 1].imshow(target, cmap="gray", vmin=0, vmax=1)
        for axis in axes[index]:
            axis.plot(straight[:, 1], straight[:, 0], color="cyan", linewidth=1.5, label="Straight proposal")
            axis.plot(route[:, 1], route[:, 0], color="orange", linewidth=1.5, label="Local widest/shortest proposal")
            axis.set_axis_off()
        axes[index, 0].set_title(f"{item['tile']}, pair {item['pair_index']}")
        axes[index, 1].set_title(f"Reachable endpoints; interior supports {item['straight_support']:.2f} / {item['route_support']:.2f}")
    axes[0, 1].legend(loc="lower right", fontsize=8)
    figure.suptitle("First three predeclared geometry counterexamples / Massachusetts Roads, V. Mnih / no repair", fontsize=11)
    figure.savefig(output / "counterexamples.jpg", dpi=120, pil_kwargs={"quality": 85})
    plt.close(figure)
    print(json.dumps(analysis, indent=2), flush=True)


if __name__ == "__main__":
    main()

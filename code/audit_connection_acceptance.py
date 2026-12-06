"""Reproduce the frozen secondary-head gate and describe source concentration."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
import torch

from calibrate_connections import read_records
from visual_connection_head import VisualConnectionHead, load_cache


def main():
    torch.set_num_threads(2)
    root = Path("runs/mass_roads/visual_connection_head")
    run = "seed_44_visual_route"
    lock = json.loads((root / f"{run}_lock.json").read_text())
    weights = torch.load(root / f"{run}.pt", map_location="cpu")
    if weights["seed"] != 44 or not weights["route_enabled"] or not weights["visual_enabled"]:
        raise ValueError("Expected the frozen secondary visual-route head")
    threshold = lock["calibration_risk"]["threshold"]
    scaler = StandardScaler()
    scaler.mean_ = np.array(weights["feature_mean"])
    scaler.scale_ = np.array(weights["feature_scale"])
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)
    model = VisualConnectionHead(scaler.n_features_in_)
    model.load_state_dict(weights["model"])
    model.eval()
    output = Path("experiments/results/2026-12-05/connection_acceptance_audit")
    output.mkdir(parents=True, exist_ok=True)
    summary = {"run": run, "threshold": threshold, "threshold_reselected": False,
               "scope": "Post-hoc audit of a previously reported nonprimary condition; no actual road repair",
               "label_semantics": "Tile-mask reachability, not existence of the proposed edge/path", "cohorts": {}}
    source_rows = []
    for split in ("valid", "test"):
        data = load_cache(root / f"{split}_features.npz")
        original = read_records(Path("runs/mass_roads/expanded_256/actual_candidates") / f"{split}_pairs.csv")
        if len(original) != len(data["labels"]):
            raise ValueError("Candidate cache size differs from original records")
        for index, row in enumerate(original):
            coordinates = tuple(int(row[name]) for name in ("start_row", "start_column", "end_row", "end_column"))
            if (row["tile"] != data["tiles"][index] or int(row["label"]) != data["labels"][index]
                    or coordinates != tuple(data["coordinates"][index])):
                raise ValueError("Candidate identity or label mismatch")
        with torch.no_grad():
            logits = model(torch.tensor(scaler.transform(data["features"]).astype(np.float32))).numpy()
        probability = expit(logits * weights["calibration_coefficient"][0][0] + weights["calibration_intercept"][0])
        if split == "valid":
            eligible_sources = lock["calibration_sources"]
            cohort = np.isin(data["sources"], eligible_sources)
            name = "calibration"
        else:
            eligible_sources = sorted(Path("data/mass_roads_probe/splits/test.txt").read_text().split())
            cohort = np.ones(len(probability), dtype=bool)
            name = "test"
            saved = {}
            with (root / "test_probabilities.csv").open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if row["run"] == run:
                        saved[int(row["pair_index"])] = float(row["probability"])
            maximum_error = max(abs(probability[index] - saved[index]) for index in range(len(probability)))
            if maximum_error > 1e-5:
                raise ValueError("CPU replay does not reproduce the saved test probabilities")
            summary["test_probability_replay_max_absolute_difference"] = float(maximum_error)
        accepted = cohort & ~data["pred_connected"] & (probability >= threshold)
        false = accepted & (data["labels"] == 0)
        counts = []
        for source in eligible_sources:
            selected = accepted & (data["sources"] == source)
            errors = false & (data["sources"] == source)
            count = int(selected.sum())
            counts.append(count)
            source_rows.append({"cohort": name, "source": source, "accepted": count,
                                "false": int(errors.sum()),
                                "false_fraction": float(errors.sum() / count) if count else "",
                                "mean_model_probability": float(probability[selected].mean()) if count else ""})
        unmatched_errors = sum(1 for index in np.flatnonzero(false)
                               if not original[index]["start_matched"] or not original[index]["end_matched"])
        total = int(accepted.sum())
        summary["cohorts"][name] = {
            "declared_sources": len(eligible_sources), "sources_with_accepts": sum(count > 0 for count in counts),
            "accepted": total, "false": int(false.sum()),
            "false_fraction": float(false.sum() / total) if total else None,
            "mean_model_probability": float(probability[accepted].mean()) if total else None,
            "model_implied_false_count": float((1 - probability[accepted]).sum()),
            "largest_source_share_of_accepts": max(counts) / total if total else None,
            "false_with_unmatched_endpoints": unmatched_errors,
            "false_with_both_matched_different_tile_components": int(false.sum()) - unmatched_errors,
        }
    if summary["cohorts"]["calibration"]["accepted"] != 36 or summary["cohorts"]["calibration"]["false"] != 3:
        raise ValueError("Frozen calibration acceptance counts were not reproduced")
    if summary["cohorts"]["test"]["accepted"] != 208 or summary["cohorts"]["test"]["false"] != 53:
        raise ValueError("Frozen test acceptance counts were not reproduced")
    with (output / "per_source.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(source_rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

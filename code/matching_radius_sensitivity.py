"""Audit fixed candidate labels under declared spatial matching tolerances."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from calibrate_connections import read_records
from predicted_endpoint_benchmark import reference_labels


def main():
    cohorts = {
        "original": Path("runs/mass_roads/predicted_endpoints_geometry"),
        "expanded_actual": Path("runs/mass_roads/expanded_256/actual_candidates"),
    }
    report = []
    for name, root in cohorts.items():
        records = read_records(root / "test_pairs.csv")
        groups = {}
        for row in records:
            groups.setdefault(row["tile"], []).append(row)
        values = {radius: [] for radius in (4, 8, 12)}
        for tile, rows in groups.items():
            with Image.open(Path("data/mass_roads_tiles/masks") / f"{tile}.png") as mask:
                target = np.asarray(mask.convert("L").resize((512, 512), Image.Resampling.NEAREST)) > 0
            candidates = [((int(row["start_row"]), int(row["start_column"])),
                           (int(row["end_row"]), int(row["end_column"]))) for row in rows]
            labels = reference_labels(target, candidates, radii=(4, 8, 12))
            if [label for label, _, _ in labels[8]] != [row["label"] for row in rows]:
                raise ValueError("The primary eight-pixel labels changed during sensitivity analysis")
            for radius in values:
                values[radius].extend([(row, label, first and second)
                                       for row, (label, first, second) in zip(rows, labels[radius])])
        for radius, cohort in values.items():
            labels = np.array([label for _, label, _ in cohort])
            record = {"cohort": name, "match_radius": radius, "pairs": len(cohort),
                      "positive_fraction": float(labels.mean()),
                      "both_endpoints_matched_fraction": float(np.mean([matched for _, _, matched in cohort]))}
            for feature in ("endpoint_score", "line_mean", "route_grid"):
                scores = np.array([row[feature] for row, _, _ in cohort])
                record[f"{feature}_ap"] = float(average_precision_score(labels, scores))
                record[f"{feature}_auc"] = float(roc_auc_score(labels, scores))
            report.append(record)
        print(f"Completed label tolerance audit for {name}", flush=True)
    output = Path("runs/mass_roads/matching_radius_sensitivity.csv")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)


if __name__ == "__main__":
    main()

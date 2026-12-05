"""Audit why endpoint reachability labels cannot authorize straight-line repair."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.draw import line

from calibrate_connections import read_records


def main():
    root = Path("runs/mass_roads/expanded_256/actual_candidates")
    grouped = {}
    for row in read_records(root / "test_pairs.csv"):
        grouped.setdefault(row["tile"], []).append(row)
    records = []
    for tile, rows in grouped.items():
        with Image.open(Path("data/mass_roads_tiles/masks") / f"{tile}.png") as image:
            target = np.asarray(image.convert("L").resize((512, 512), Image.Resampling.NEAREST)) > 0
        distances = ndimage.distance_transform_edt(~target)
        for row in rows:
            coordinates = [int(row[name]) for name in ("start_row", "start_column", "end_row", "end_column")]
            sampled = distances[line(*coordinates)]
            records.append({"tile": tile, "label": int(row["label"]),
                            "pred_connected": int(row["pred_connected"]),
                            "line_road_fraction": float((sampled == 0).mean()),
                            "line_within_4_pixels_fraction": float((sampled <= 4).mean()),
                            "line_max_distance_to_road": float(sampled.max())})
    summary = {"scope": "Post-hoc ground-truth geometry audit, no feature/model/repair selection",
               "note": "Curved true routes can have low straight-line overlap. This is not an edge-existence label or a repair evaluation.",
               "cohorts": {}}
    for name, cohort in (
        ("all", records),
        ("reachable", [row for row in records if row["label"]]),
        ("reachable_predicted_disconnected", [row for row in records if row["label"] and not row["pred_connected"]]),
    ):
        overlap = np.array([row["line_within_4_pixels_fraction"] for row in cohort])
        summary["cohorts"][name] = {
            "count": len(cohort),
            "mean_line_road_fraction": float(np.mean([row["line_road_fraction"] for row in cohort])),
            "mean_line_within_4_pixels_fraction": float(overlap.mean()),
            "fraction_below_half_within_4_pixels": float((overlap < .5).mean()),
            "line_within_4_pixels_fraction_quantiles": np.quantile(overlap, [0, .25, .5, .75, 1]).tolist(),
        }
    output = Path("runs/mass_roads/candidate_geometry_audit")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_candidate.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

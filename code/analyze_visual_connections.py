"""Summarize all declared visual-head seeds using paired source resampling."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/matplotlib-cache").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from route_diagnostic import paired_bootstrap


def main():
    root = Path("runs/mass_roads/visual_connection_head")
    summary = json.loads((root / "results.json").read_text())
    records = {}
    with (root / "test_probabilities.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            index = int(row["pair_index"])
            record = records.setdefault(index, {"tile": row["tile"], "label": int(row["label"])})
            if record["tile"] != row["tile"] or record["label"] != int(row["label"]):
                raise ValueError("Visual-head comparisons require identical candidate labels and order")
            record[row["run"]] = float(row["probability"])
    comparisons = {}
    for seed in (42, 43, 44):
        comparisons[f"seed_{seed}_route_increment"] = (f"seed_{seed}_visual_route", f"seed_{seed}_visual_no_route")
        comparisons[f"seed_{seed}_visual_increment"] = (f"seed_{seed}_visual_route", f"seed_{seed}_scalar_route")
    ordered = [records[index] for index in sorted(records)]
    output = paired_bootstrap(ordered, comparisons=comparisons)
    output["note"] = "Intervals condition on each fitted head. Three head seeds do not measure segmentation-training variability."
    (root / "paired_comparison.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    labels = np.array([row["label"] for row in ordered])
    conditions = (("scalar_route", "Scalar + route"), ("visual_no_route", "Visual, no route"),
                  ("visual_route", "Visual + route"))
    for condition, name in conditions:
        run = f"seed_42_{condition}"
        values = np.array([row[run] for row in ordered])
        metrics = next(row["test"] for row in summary["results"] if row["run"] == run)
        precision, recall, _ = precision_recall_curve(labels, values)
        axes[0].plot(recall, precision, label=f"{name}, AP {metrics['average_precision']:.3f}")
        mean_probability, true_fraction = [], []
        for lower in np.arange(0, 1, .1):
            selected = (values >= lower) & (values < lower + .1 if lower < .9 else values <= 1)
            if selected.sum() >= 30:
                mean_probability.append(values[selected].mean())
                true_fraction.append(labels[selected].mean())
        axes[1].plot(mean_probability, true_fraction, marker="o", label=name)
    axes[0].axhline(labels.mean(), color="gray", linestyle=":", label="Prevalence")
    axes[0].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1), title="Fixed test candidates, primary seed 42")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].set(xlabel="Mean calibrated probability", ylabel="Observed positive fraction",
                xlim=(0, 1), ylim=(0, 1), title="Reliability, bins with at least 30 pairs")
    for axis in axes:
        axis.legend(fontsize=8)
    figure.savefig(root / "connection_diagnostic.png", dpi=180)
    plt.close(figure)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

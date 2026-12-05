"""Plot connection ranking and calibrated probabilities from exported predictions."""

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/matplotlib-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="runs/mass_roads/predicted_endpoints")
    parser.add_argument("--geometry", action="store_true", help="Compare the stronger geometry baselines.")
    args = parser.parse_args()
    root = Path(args.data_dir)
    with (root / "test_probabilities.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    comparisons = (("endpoint", "Endpoint", "#777777"),
                   ("line", "Line features", "#d97706"),
                   ("route", "Line + route", "#2563eb"))
    if args.geometry:
        comparisons = (("endpoint", "Endpoint", "#777777"),
                       ("line_geometry", "Line + geometry", "#d97706"),
                       ("route_geometry", "Geometry + route", "#2563eb"))
    for name, label, color in comparisons:
        rows = [row for row in records if row["model"] == name]
        if not rows:
            raise ValueError(f"Missing model predictions: {name}")
        target = np.array([int(float(row["label"])) for row in rows])
        probability = np.array([float(row["probability"]) for row in rows])
        precision, recall, _ = precision_recall_curve(target, probability)
        axes[0].plot(recall, precision, color=color,
                     label=f"{label}, AP {average_precision_score(target, probability):.3f}")
        false_positive, true_positive, _ = roc_curve(target, probability)
        axes[1].plot(false_positive, true_positive, color=color,
                     label=f"{label}, AUC {roc_auc_score(target, probability):.3f}")
        observed, predicted = calibration_curve(target, probability, n_bins=10)
        counts = np.bincount(np.minimum((probability * 10).astype(int), 9), minlength=10)
        supported = counts[counts > 0] >= 30
        axes[2].plot(predicted[supported], observed[supported], "o-", color=color, label=label)
    axes[0].axhline(target.mean(), color="black", linestyle="--", linewidth=1,
                   label=f"Positive fraction {target.mean():.3f}")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Predicted endpoint candidates")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[1].set(xlabel="False-positive rate", ylabel="True-positive rate", title="Connection discrimination")
    axes[2].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[2].set(xlabel="Mean predicted probability", ylabel="Observed positive fraction", title="Reliability (bins with at least 30 pairs)")
    for axis in axes:
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(alpha=.2)
        axis.legend(fontsize=8, loc="best")
    filename = "connection_diagnostic_geometry.png" if args.geometry else "connection_diagnostic.png"
    figure.savefig(root / filename, dpi=200)
    plt.close(figure)
    print(root / filename)


if __name__ == "__main__":
    main()

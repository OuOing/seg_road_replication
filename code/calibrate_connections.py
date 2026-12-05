"""Fit connection classifiers on validation sources and calibrate on disjoint sources."""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from route_diagnostic import paired_bootstrap


FEATURES = {
    "endpoint": ["endpoint_score"],
    "line": ["endpoint_score", "line_mean", "distance"],
    "route": ["endpoint_score", "line_mean", "distance", "route_grid"],
    "route_pcs": ["endpoint_score", "line_mean", "distance", "route_grid", "pcs_line_mean"],
    "line_geometry": ["endpoint_score", "line_mean", "distance", "minimum_alignment", "minimum_trace_steps"],
    "route_geometry": ["endpoint_score", "line_mean", "distance", "minimum_alignment", "minimum_trace_steps", "route_grid"],
}


def read_records(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return [{key: value if key in ("tile", "source") else float(value)
             for key, value in row.items()} for row in rows]


def matrix(records, columns):
    return np.array([[row[column] for column in columns] for row in records])


def probability_metrics(labels, probabilities):
    if len(labels) == 0:
        return {"count": 0}
    bins = []
    ece = 0.0
    for index in range(10):
        selected = np.minimum((probabilities * 10).astype(int), 9) == index
        if selected.any():
            predicted = float(probabilities[selected].mean())
            observed = float(labels[selected].mean())
            ece += selected.mean() * abs(predicted - observed)
            bins.append({"bin": index, "count": int(selected.sum()),
                         "mean_probability": predicted, "positive_fraction": observed})
    both_classes = len(np.unique(labels)) == 2
    return {"count": len(labels), "positive_fraction": float(labels.mean()),
            "average_precision": float(average_precision_score(labels, probabilities)) if both_classes else None,
            "roc_auc": float(roc_auc_score(labels, probabilities)) if both_classes else None,
            "brier": float(brier_score_loss(labels, probabilities)), "ece": float(ece), "bins": bins}


def select_risk_threshold(labels, probabilities):
    choices = []
    for threshold in np.linspace(.5, .99, 50):
        accepted = probabilities >= threshold
        if accepted.sum() >= 30:
            false_fraction = float(1 - labels[accepted].mean())
            if false_fraction <= .1:
                choices.append({"threshold": float(threshold), "accepted": int(accepted.sum()),
                                "false_fraction": false_fraction})
    return max(choices, key=lambda row: row["accepted"]) if choices else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="runs/mass_roads/predicted_endpoints")
    parser.add_argument("--validation-sources", default="data/mass_roads_probe/splits/valid.txt")
    parser.add_argument("--source-split-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = Path(args.data_dir)
    output = args.output_dir or root
    output.mkdir(parents=True, exist_ok=True)
    validation = read_records(root / "valid_pairs.csv")
    features = {name: columns for name, columns in FEATURES.items() if set(columns) <= set(validation[0])}
    sources = sorted(Path(args.validation_sources).read_text().split())
    if len(sources) != 14:
        raise ValueError(f"Expected 14 validation source IDs, got {len(sources)}")
    if not {row["source"] for row in validation} <= set(sources):
        raise ValueError("Candidate source IDs do not match the declared validation split")
    sources = list(np.random.default_rng(args.source_split_seed).permutation(sources))
    fit_sources, calibration_sources = sources[:7], sources[7:]
    fitting = [row for row in validation if row["source"] in fit_sources]
    calibration = [row for row in validation if row["source"] in calibration_sources]
    fitted_labels = np.array([row["label"] for row in fitting], dtype=int)
    calibrated_labels = np.array([row["label"] for row in calibration], dtype=int)
    if len(np.unique(fitted_labels)) != 2 or len(np.unique(calibrated_labels)) != 2:
        raise ValueError("Both fitting and calibration cohorts need two classes")
    calibration_disconnected = np.array([not row["pred_connected"] for row in calibration])
    models = {}
    parameters = {}
    risk_locks = {}
    for name, columns in features.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=42))
        model.fit(matrix(fitting, columns), fitted_labels)
        logits = model.decision_function(matrix(calibration, columns)).reshape(-1, 1)
        calibrator = LogisticRegression(C=1000, max_iter=1000, random_state=42)
        calibrator.fit(logits, calibrated_labels)
        probability = calibrator.predict_proba(logits)[:, 1]
        risk_locks[name] = select_risk_threshold(
            calibrated_labels[calibration_disconnected], probability[calibration_disconnected])
        models[name] = (model, calibrator)
        scaler = model.named_steps["standardscaler"]
        classifier = model.named_steps["logisticregression"]
        parameters[name] = {
            "features": columns, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "classifier_coefficient": classifier.coef_.tolist(),
            "classifier_intercept": classifier.intercept_.tolist(),
            "calibration_coefficient": calibrator.coef_.tolist(),
            "calibration_intercept": calibrator.intercept_.tolist(),
        }
    lock = {"fit_sources": fit_sources, "calibration_sources": calibration_sources,
            "source_split_seed": args.source_split_seed,
            "features": features, "parameters": parameters, "risk_thresholds": risk_locks,
            "risk_rule": "calibration disconnected cohort: >=30 accepts, empirical false fraction <=0.1"}
    (output / "calibration_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    joblib.dump(models, output / "calibrators.joblib")
    print("Calibration sources, models and repair thresholds locked before reading test candidates.", flush=True)
    test = read_records(root / "test_pairs.csv")
    labels = np.array([row["label"] for row in test], dtype=int)
    disconnected = np.array([not row["pred_connected"] for row in test])
    summary = {"fit_count": len(fitting), "calibration_count": len(calibration),
               "test_count": len(test), "models": {}, "raw_scores": {}}
    for name in ("endpoint_score", "line_mean", "route_grid"):
        values = np.array([row[name] for row in test])
        summary["raw_scores"][name] = {
            "all": probability_metrics(labels, values),
            "disconnected": probability_metrics(labels[disconnected], values[disconnected])}
    output_records = []
    model_probabilities = {}
    for name, columns in features.items():
        model, calibrator = models[name]
        raw = model.predict_proba(matrix(test, columns))[:, 1]
        logits = model.decision_function(matrix(test, columns)).reshape(-1, 1)
        probability = calibrator.predict_proba(logits)[:, 1]
        model_probabilities[name] = probability
        report = {"uncalibrated": probability_metrics(labels, raw),
                  "calibrated": probability_metrics(labels, probability),
                  "disconnected_calibrated": probability_metrics(labels[disconnected], probability[disconnected])}
        chosen = risk_locks[name]
        if chosen is not None:
            accepted = disconnected & (probability >= chosen["threshold"])
            report["test_risk"] = {"accepted": int(accepted.sum()),
                                   "false_fraction": float(1 - labels[accepted].mean()) if accepted.any() else None,
                                   "true_connections": int(labels[accepted].sum())}
        else:
            report["test_risk"] = None
        summary["models"][name] = report
        for row, value in zip(test, probability):
            output_records.append({"model": name, "tile": row["tile"], "source": row["source"],
                                   "start_row": row["start_row"], "start_column": row["start_column"],
                                   "end_row": row["end_row"], "end_column": row["end_column"],
                                   "label": row["label"], "pred_connected": row["pred_connected"],
                                   "probability": float(value)})
    with (output / "test_probabilities.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_records[0]))
        writer.writeheader()
        writer.writerows(output_records)
    bootstrap_records = [
        {"tile": row["tile"], "label": row["label"],
         **{name: float(values[index]) for name, values in model_probabilities.items()}}
        for index, row in enumerate(test)
    ]
    comparisons = {"route_minus_line": ("route", "line"),
                   "route_pcs_minus_line": ("route_pcs", "line")}
    if "route_geometry" in model_probabilities:
        comparisons["route_geometry_minus_line_geometry"] = ("route_geometry", "line_geometry")
    summary["bootstrap"] = paired_bootstrap(bootstrap_records, comparisons=comparisons)
    (output / "calibration_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({name: value["test_risk"] for name, value in summary["models"].items()}, indent=2))


if __name__ == "__main__":
    main()

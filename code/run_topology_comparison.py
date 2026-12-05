"""Compare frozen segmentation models under a common local topology protocol."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from topology_diagnostic import aggregate_topology


def bootstrap_differences(root, repeats=500):
    per_model = {}
    for name in ("pcs_on", "pcs_off", "expanded_256"):
        with (root / name / "per_tile.csv").open(newline="", encoding="utf-8") as stream:
            grouped = {}
            for row in csv.DictReader(stream):
                source = row["tile"].rsplit("_y", 1)[0]
                values = grouped.setdefault(source, {key: 0.0 for key in row if key != "tile"})
                for key in values:
                    values[key] += float(row[key])
        per_model[name] = grouped
    sources = sorted(per_model["pcs_on"])
    if any(set(model) != set(sources) for model in per_model.values()):
        raise ValueError("Bootstrap requires matching test sources")
    comparisons = {"pcs_on_minus_off": ("pcs_on", "pcs_off"),
                   "expanded_minus_pcs_on": ("expanded_256", "pcs_on")}
    differences = {name: {metric: [] for metric in ("cldice", "bidirectional_path_similarity")}
                   for name in comparisons}
    generator = np.random.default_rng(2026)
    for _ in range(repeats):
        selected = [sources[index] for index in generator.integers(len(sources), size=len(sources))]
        metrics = {name: aggregate_topology([records[source] for source in selected])
                   for name, records in per_model.items()}
        for name, (first, second) in comparisons.items():
            for metric in differences[name]:
                differences[name][metric].append(metrics[first][metric] - metrics[second][metric])
    return {"sources": len(sources), "repeats": repeats,
            "paired_percentile_intervals_95": {
                name: {metric: np.quantile(values, [.025, .975]).tolist() for metric, values in scores.items()}
                for name, scores in differences.items()}}


def main():
    expanded = Path("runs/mass_roads/expanded_256")
    started = time.monotonic()
    while not (expanded / "evaluation_complete.json").exists():
        if time.monotonic() - started > 7200:
            raise TimeoutError("Expanded-model evaluation did not complete")
        time.sleep(15)
    models = json.loads(Path("runs/mass_roads/autonomous/locked_models.json").read_text())
    models["expanded_256"] = json.loads((expanded / "locked_model.json").read_text())
    root = Path("runs/mass_roads/topology_comparison")
    root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, model in models.items():
        output = root / name
        subprocess.run([
            sys.executable, "-u", "code/topology_diagnostic.py",
            "--checkpoint", model["checkpoint"], "--threshold", str(model["threshold"]),
            "--output-dir", str(output),
        ], check=True, timeout=900)
        summary[name] = json.loads((output / "summary.json").read_text())
        print(f"Completed topology metrics for {name}", flush=True)
    counts = {model["totals"]["forward_pairs"] for model in summary.values()}
    if len(counts) != 1:
        raise ValueError("Reference control-point counts must match across models")
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (root / "bootstrap.json").write_text(json.dumps(bootstrap_differences(root), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Report all predeclared calibration source splits without selecting a seed."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "2"
    environment["MKL_NUM_THREADS"] = "2"
    cohorts = {
        "original": Path("runs/mass_roads/predicted_endpoints_geometry"),
        "expanded_actual": Path("runs/mass_roads/expanded_256/actual_candidates"),
    }
    records = []
    for cohort, root in cohorts.items():
        for seed in (42, 43, 44, 45, 46):
            output = root if seed == 42 else root / "source_split_sensitivity" / str(seed)
            output.mkdir(parents=True, exist_ok=True)
            if seed != 42:
                with (output / "calibration.log").open("w", encoding="utf-8") as stream:
                    subprocess.run([
                        sys.executable, "code/calibrate_connections.py", "--data-dir", str(root),
                        "--source-split-seed", str(seed), "--output-dir", str(output),
                    ], stdout=stream, stderr=subprocess.STDOUT, check=True, env=environment, timeout=300)
            report = json.loads((output / "calibration_results.json").read_text())
            lock = json.loads((output / "calibration_lock.json").read_text())
            for model, values in report["models"].items():
                metrics = values["calibrated"]
                risk = values["test_risk"]
                records.append({"cohort": cohort, "source_split_seed": seed, "model": model,
                                "average_precision": metrics["average_precision"],
                                "roc_auc": metrics["roc_auc"], "brier": metrics["brier"], "ece": metrics["ece"],
                                "calibration_risk_rule_passed": lock["risk_thresholds"][model] is not None,
                                "test_accepted": risk["accepted"] if risk else 0,
                                "test_false_fraction": risk["false_fraction"] if risk else None})
            print(f"Completed {cohort}, source split seed {seed}", flush=True)
    output = Path("runs/mass_roads/calibration_split_sensitivity.csv")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()

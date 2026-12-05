"""Evaluate the bounded expanded-data run and its actual/fixed endpoint cohorts."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from evaluate_pcs_comparison import evaluate


def main():
    root = Path("runs/mass_roads/expanded_256")
    waiting_started = time.monotonic()
    while not (root / "status.json").exists():
        if time.monotonic() - waiting_started > 6300:
            raise TimeoutError("Expanded training did not finish within the declared waiting budget")
        time.sleep(15)
    if json.loads((root / "status.json").read_text())["returncode"]:
        raise RuntimeError("Training failed; evaluation is not valid")
    path = root / "best.pt"
    rows = evaluate(path, "valid", (.3, .4, .5, .6, .7, .8, .9), root / "validation.csv")
    selected = max(rows, key=lambda row: row["iou"])
    checkpoint = torch.load(path, map_location="cpu")
    locked = {"checkpoint": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "epoch": checkpoint["epoch"], "threshold": selected["threshold"],
              "validation": selected}
    (root / "locked_model.json").write_text(json.dumps(locked, indent=2))
    test = evaluate(path, "test", sorted({.5, selected["threshold"]}), root / "test.csv")
    locked["test"] = next(row for row in test if row["threshold"] == selected["threshold"])
    locked["test_fixed_05"] = next(row for row in test if row["threshold"] == .5)
    (root / "evaluation.json").write_text(json.dumps(locked, indent=2))
    environment = os.environ.copy()
    environment["CUDA_LAUNCH_BLOCKING"] = "1"
    for cohort, extra in (("actual_candidates", []),
                          ("fixed_candidates", ["--candidate-dir", "runs/mass_roads/predicted_endpoints_geometry"])):
        output = root / cohort
        subprocess.run([
            sys.executable, "-u", "code/predicted_endpoint_benchmark.py", "--checkpoint", str(path),
            "--output-dir", str(output), *extra,
        ], check=True, env=environment, timeout=1800)
        subprocess.run([sys.executable, "code/calibrate_connections.py", "--data-dir", str(output)],
                       check=True, timeout=600)
        subprocess.run([sys.executable, "code/plot_connection_results.py", "--data-dir", str(output)],
                       check=True, timeout=120)
    (root / "evaluation_complete.json").write_text(json.dumps({"complete": True, "epoch": locked["epoch"]}))
    print("Expanded-data evaluation and both endpoint audits complete.", flush=True)


if __name__ == "__main__":
    main()

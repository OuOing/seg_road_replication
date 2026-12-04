"""Run the predeclared, bounded PCS continuation comparison."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    root = Path("runs/mass_roads/autonomous")
    root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["CUDA_LAUNCH_BLOCKING"] = "1"
    started = time.monotonic()
    records = []
    for name, alpha in (("pcs_on", "0.2"), ("pcs_off", "0")):
        output = root / name
        output.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "-u", "code/train.py",
            "--image-dir", "data/mass_roads_tiles/images",
            "--mask-dir", "data/mass_roads_tiles/masks",
            "--train-list", "data/mass_roads_tiles/splits/train.txt",
            "--val-list", "data/mass_roads_tiles/splits/valid.txt",
            "--output-dir", str(output),
            "--resume", "runs/mass_roads/segroad-s-tiles/best.pt",
            "--resume-learning-rate", "0.00005",
            "--model-size", "s", "--epochs", "57", "--batch-size", "2",
            "--seg-pos-weight", "5", "--pcs-pos-weight", "5",
            "--dice-weight", "1", "--pcs-alpha", alpha,
            "--num-workers", "0", "--log-interval", "0",
            "--patience", "5", "--seed", "42", "--device", "cuda",
        ]
        (output / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        remaining = 5400 - (time.monotonic() - started)
        if remaining <= 0:
            break
        print(f"Starting {name}", flush=True)
        phase_start = time.monotonic()
        with (output / "train.log").open("w", encoding="utf-8") as log:
            try:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        env=environment, timeout=remaining)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = -1
        record = {"experiment": name, "returncode": code,
                  "elapsed_seconds": time.monotonic() - phase_start}
        records.append(record)
        (root / "run_status.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(json.dumps(record), flush=True)
        if code:
            raise RuntimeError(f"{name} failed; inspect its training log before resuming")


if __name__ == "__main__":
    main()

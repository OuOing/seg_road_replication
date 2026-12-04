"""Lock validation-selected thresholds, then evaluate the sealed test split."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def evaluate(checkpoint, split, thresholds, output):
    command = [
        sys.executable, "code/threshold_sweep.py", "--checkpoint", str(checkpoint),
        "--image-dir", "data/mass_roads_tiles/images",
        "--mask-dir", "data/mass_roads_tiles/masks",
        "--split-list", f"data/mass_roads_tiles/splits/{split}.txt",
        "--model-size", "s", "--batch-size", "2", "--device", "cuda",
        "--thresholds", ",".join(str(value) for value in thresholds),
        "--output-csv", str(output),
    ]
    subprocess.run(command, check=True)
    return read_rows(output)


def main():
    root = Path("runs/mass_roads/autonomous")
    checkpoints = {
        "initial": Path("runs/mass_roads/segroad-s-tiles/best.pt"),
        "pcs_on": root / "pcs_on/best.pt",
        "pcs_off": root / "pcs_off/best.pt",
    }
    locked = {}
    for name, checkpoint_path in checkpoints.items():
        output = root / name
        output.mkdir(parents=True, exist_ok=True)
        rows = evaluate(checkpoint_path, "valid", (.3, .4, .5, .6, .7, .8, .9),
                        output / "validation.csv")
        selected = max(rows, key=lambda row: row["iou"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        locked[name] = {
            "checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"],
            "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "threshold": selected["threshold"], "validation": selected,
            "validation_fixed_05": next(row for row in rows if row["threshold"] == .5),
        }
    (root / "locked_models.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print("All model hashes and thresholds locked before test inference.", flush=True)
    for name, record in locked.items():
        thresholds = sorted({.5, record["threshold"]})
        rows = evaluate(Path(record["checkpoint"]), "test", thresholds, root / name / "test.csv")
        record["test"] = next(row for row in rows if row["threshold"] == record["threshold"])
        record["test_fixed_05"] = next(row for row in rows if row["threshold"] == .5)
    (root / "evaluation.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print(json.dumps(locked, indent=2))


if __name__ == "__main__":
    main()

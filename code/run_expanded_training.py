"""Wait for the declared 256-source download, then run bounded continuation."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    source = Path("data/mass_roads_256")
    output = Path("runs/mass_roads/expanded_256")
    output.mkdir(parents=True, exist_ok=True)
    waiting_started = time.monotonic()
    while not (source / "manifest.json").exists():
        if time.monotonic() - waiting_started > 3600:
            raise TimeoutError("Dataset preparation did not finish within one hour")
        time.sleep(15)
    manifest = json.loads((source / "manifest.json").read_text())
    if len(manifest["files"]) != 638:
        raise ValueError("Expected 256 training, 14 validation and 49 test source pairs")
    subprocess.run([
        sys.executable, "code/prepare_road_tiles.py", "--source-dir", str(source),
        "--output-dir", "data/mass_roads_256_tiles", "--splits", "train", "valid", "test",
    ], check=True)
    command = [
        sys.executable, "-u", "code/train.py",
        "--image-dir", "data/mass_roads_256_tiles/images",
        "--mask-dir", "data/mass_roads_256_tiles/masks",
        "--train-list", "data/mass_roads_256_tiles/splits/train.txt",
        "--val-list", "data/mass_roads_256_tiles/splits/valid.txt",
        "--output-dir", str(output),
        "--resume", "runs/mass_roads/autonomous/pcs_on/best.pt",
        "--resume-learning-rate", "0.00005", "--model-size", "s",
        "--epochs", "65", "--batch-size", "2", "--seg-pos-weight", "5",
        "--pcs-pos-weight", "5", "--dice-weight", "1", "--pcs-alpha", "0.2",
        "--patience", "5", "--num-workers", "0", "--log-interval", "576",
        "--seed", "42", "--device", "cuda",
    ]
    (output / "command.json").write_text(json.dumps(command, indent=2))
    environment = os.environ.copy()
    environment["CUDA_LAUNCH_BLOCKING"] = "1"
    started = time.monotonic()
    with (output / "train.log").open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, env=environment, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=5400)
    status = {"returncode": result.returncode, "wall_seconds": time.monotonic() - started}
    (output / "status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status), flush=True)
    if result.returncode:
        raise RuntimeError("Expanded training failed; inspect its log")


if __name__ == "__main__":
    main()

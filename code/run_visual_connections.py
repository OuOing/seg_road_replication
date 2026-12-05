"""Prepare disjoint source tiles and run the declared frozen-feature comparison."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    source = Path("data/mass_roads_connection_head")
    output = Path("runs/mass_roads/visual_connection_head")
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / "manifest.json").read_text())
    if len(manifest["files"]) != 156:
        raise ValueError("Expected 64 training and 14 validation source pairs")
    subprocess.run([
        sys.executable, "code/prepare_road_tiles.py", "--source-dir", str(source),
        "--output-dir", "data/mass_roads_connection_tiles", "--splits", "train",
    ], check=True)
    environment = os.environ.copy()
    environment["CUDA_LAUNCH_BLOCKING"] = "1"
    environment["OMP_NUM_THREADS"] = "2"
    environment["MKL_NUM_THREADS"] = "2"
    started = time.monotonic()
    for phase in ("extract", "train"):
        with (output / f"{phase}.log").open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable, "-u", "code/visual_connection_head.py", phase],
                           stdout=stream, stderr=subprocess.STDOUT, env=environment,
                           check=True, timeout=max(1, 3600 - (time.monotonic() - started)))
        print(f"Completed visual head {phase}", flush=True)
    (output / "status.json").write_text(json.dumps({"complete": True, "wall_seconds": time.monotonic() - started}))


if __name__ == "__main__":
    main()

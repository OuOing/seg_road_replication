"""Prepare the complete official source split and run declared continuation stages."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from PIL import Image
import torch

from evaluate_pcs_comparison import evaluate


ROOT = Path("runs/mass_roads/full_1108")
SOURCE = Path("data/mass_roads_full")
TILES = Path("data/mass_roads_full_tiles")


def status(phase, **details):
    record = {"phase": phase, "updated_unix": time.time(), **details}
    temporary = ROOT / "status.json.part"
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(ROOT / "status.json")
    print(json.dumps(record), flush=True)


def run(phase, command):
    if (ROOT / "STOP_REQUESTED").exists():
        raise InterruptedError("Stop requested before next phase")
    status(phase, command=command)
    (ROOT / f"{phase}_command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    with (ROOT / f"{phase}.log").open("a", encoding="utf-8") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def audit():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    if len(manifest["files"]) != 2342:
        raise ValueError("Expected 1108 train, 14 valid, 49 test image/mask pairs")
    groups = {}
    for split, count in (("train", 1108), ("valid", 14), ("test", 49)):
        names = (SOURCE / "splits" / f"{split}.txt").read_text().split()
        groups[split] = {name.removeprefix(f"{split}_") for name in names}
        if len(names) != count or len(groups[split]) != count:
            raise ValueError(f"Unexpected source count: {split}")
    if any(groups[a] & groups[b] for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))):
        raise ValueError("Source split leakage")
    for record in manifest["files"]:
        path = SOURCE / record["path"].replace("\\", "/")
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Hash mismatch: {path}")
        with Image.open(path) as image:
            if image.size != (1500, 1500):
                raise ValueError(f"Unexpected dimensions: {path}")
            image.verify()
    report = {"files_verified": len(manifest["files"]),
              "sources": {key: len(value) for key, value in groups.items()},
              "source_overlap": 0, "includes_prior_connection_training_sources": True}
    (ROOT / "data_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def train(stage, checkpoint, learning_rate, extra_epochs, patience):
    epoch = torch.load(checkpoint, map_location="cpu")["epoch"] if checkpoint else 0
    output = ROOT / stage
    completion = output / "stage_complete.json"
    if completion.exists():
        if not (output / "best.pt").exists():
            raise FileNotFoundError(output / "best.pt")
        return output / "best.pt"
    if (output / "last.pt").exists():
        resume = output / "last.pt"
    elif (output / "best.pt").exists():
        resume = output / "best.pt"
    else:
        if (output / "best_model_only.pt").exists():
            raise FileNotFoundError("Portable model exists but full optimizer checkpoints are missing; refusing to silently restart this stage")
        resume = checkpoint
    command = [sys.executable, "-u", "code/train.py",
               "--image-dir", str(TILES / "images"), "--mask-dir", str(TILES / "masks"),
               "--train-list", str(TILES / "splits/train.txt"),
               "--val-list", str(TILES / "splits/valid.txt"), "--output-dir", str(output),
               "--learning-rate", str(learning_rate),
               "--model-size", "s", "--epochs", str(epoch + extra_epochs), "--batch-size", "2",
               "--seg-pos-weight", "5", "--pcs-pos-weight", "5", "--dice-weight", "1",
               "--pcs-alpha", "0.2", "--patience", str(patience), "--num-workers", "0",
               "--log-interval", "250", "--seed", "42", "--device", "cuda"]
    if resume:
        command.extend(["--resume", str(resume), "--resume-learning-rate", str(learning_rate)])
    run(stage, command)
    completion.write_text(json.dumps({"complete": True, "maximum_epoch": epoch + extra_epochs}), encoding="utf-8")
    return output / "best.pt"


def main(from_scratch=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    initial = None if from_scratch else Path("runs/mass_roads/expanded_256/best.pt")
    if initial is not None and not initial.exists():
        raise FileNotFoundError("Initial segmentation checkpoint is missing; use --from-scratch explicitly for a new baseline")
    initialization = {"from_scratch": from_scratch, "initial_checkpoint": str(initial) if initial else None,
                      "seed": 42, "stage_1_maximum_epochs": 30 if from_scratch else 20}
    initialization_path = ROOT / "initialization.json"
    if initialization_path.exists() and json.loads(initialization_path.read_text()) != initialization:
        raise ValueError("Cannot mix initialization modes in the same run directory")
    initialization_path.write_text(json.dumps(initialization, indent=2), encoding="utf-8")
    if shutil.disk_usage(".").free < 30 * 1024**3:
        raise RuntimeError("At least 30 GiB free space required before full preparation")
    started = time.monotonic()
    for folder in ("images", "masks"):
        destination = SOURCE / folder
        destination.mkdir(parents=True, exist_ok=True)
        for path in (Path("data/mass_roads_connection_head") / folder).glob("train_*"):
            if not (destination / path.name).exists():
                shutil.copyfile(path, destination / path.name)
    if not (SOURCE / "manifest.json").exists():
        run("download", [sys.executable, "-u", "code/prepare_mass_roads.py",
                         "--output-dir", str(SOURCE), "--train-count", "1108", "--valid-count", "14",
                         "--test-count", "49", "--reuse-dir", "data/mass_roads_256", "--workers", "8"])
    status("source_audit")
    audit()
    if (TILES / "manifest.json").exists():
        tiles = json.loads((TILES / "manifest.json").read_text())
        expected_sources = {name for split in ("train", "valid")
                            for name in (SOURCE / "splits" / f"{split}.txt").read_text().split()}
        tile_sources = {Path(row["source"]).stem for row in tiles["tiles"]}
        if len(tiles["tiles"]) != 10098 or tiles["tile_size"] != 500 or tile_sources != expected_sources:
            raise ValueError("Existing full-source tile manifest does not match this run")
    else:
        run("tiles", [sys.executable, "-u", "code/prepare_road_tiles.py", "--source-dir", str(SOURCE),
                      "--output-dir", str(TILES), "--splits", "train", "valid"])
    checkpoint = train("stage_1", initial, .0001 if from_scratch else .00005, 30 if from_scratch else 20, 6)
    checkpoint = train("stage_2", checkpoint, .00002, 10, 4)
    if (ROOT / "STOP_REQUESTED").exists():
        raise InterruptedError("Stop requested before final evaluation")
    status("validation_threshold")
    rows = evaluate(checkpoint, "valid", (.3, .4, .5, .6, .7, .8, .9), ROOT / "validation.csv")
    selected = max(rows, key=lambda row: row["iou"])
    lock = {"checkpoint": str(checkpoint), "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "threshold": selected["threshold"], "validation": selected}
    (ROOT / "locked_model.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    status("test_evaluation")
    rows = evaluate(checkpoint, "test", sorted({.5, selected["threshold"]}), ROOT / "test.csv")
    lock["test"] = next(row for row in rows if row["threshold"] == selected["threshold"])
    (ROOT / "evaluation.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    status("complete", wall_seconds=time.monotonic() - started, evaluation=lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-scratch", action="store_true",
                        help="Explicitly initialize a new baseline when the previous segmentation weights are unavailable")
    parser.add_argument("--cuda-launch-blocking", choices=("0", "1"), default="1",
                        help="Keep 1 for this host after an asynchronous cuBLAS failure; 0 is an explicit override")
    args = parser.parse_args()
    os.environ["CUDA_LAUNCH_BLOCKING"] = args.cuda_launch_blocking
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "execution_events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"started_unix": time.time(), "from_scratch": args.from_scratch,
                                 "cuda_launch_blocking": args.cuda_launch_blocking,
                                 "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}) + "\n")
    try:
        main(args.from_scratch)
    except Exception as error:
        status("failed", error=repr(error))
        raise

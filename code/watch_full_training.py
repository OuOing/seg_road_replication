"""Watch the active run and retain a portable copy of each best model."""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from train import save_checkpoint


def backup_model(path):
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    metadata = path.with_name("best_model_only.json")
    portable = path.with_name("best_model_only.pt")
    if metadata.exists() and portable.exists():
        existing = json.loads(metadata.read_text())
        if existing["source_checkpoint_sha256"] == digest and "validation_metrics" in existing:
            return
    checkpoint = torch.load(io.BytesIO(content), map_location="cpu")
    payload = {key: checkpoint[key] for key in ("epoch", "model", "args", "metrics", "best_iou")
               if key in checkpoint}
    payload["optimizer_included"] = False
    save_checkpoint(payload, portable)
    record = {"epoch": checkpoint["epoch"], "source_checkpoint_sha256": digest,
              "model_only_sha256": hashlib.sha256(portable.read_bytes()).hexdigest(),
              "bytes": portable.stat().st_size,
              "validation_metrics": checkpoint.get("metrics", {}),
              "note": "Portable inference weights; full optimizer resume still uses best.pt or last.pt"}
    metadata.write_text(json.dumps(record, indent=2), encoding="utf-8")


def main(root=None):
    root = Path(root) if root is not None else Path("runs/mass_roads/full_1108")
    signatures = {}
    recovery_process = None
    while True:
        state = json.loads((root / "status.json").read_text())
        for stage in ("stage_1", "stage_2"):
            path = root / stage / "best.pt"
            if path.exists():
                signature = (path.stat().st_mtime_ns, path.stat().st_size)
                if signatures.get(stage) != signature:
                    backup_model(path)
                    signatures[stage] = signature
        phase = state["phase"]
        log = root / f"{phase}.log"
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []
        print(json.dumps({"phase": phase, "latest_log_line": lines[-1] if lines else None,
                          "portable_backups": list(signatures)}), flush=True)
        if phase == "complete":
            from export_full_training_results import main as export_results
            export_results()
            break
        if phase == "failed" and not (root / "STOP_REQUESTED").exists():
            if recovery_process is not None and recovery_process.poll() is None:
                # A new runner may still be importing libraries before it updates status.
                time.sleep(3)
                continue
            error = state.get("error", "")
            training_failure = "CalledProcessError" in error and "code/train.py" in error
            failures = root / "automatic_gpu_recoveries.jsonl"
            attempts = len(failures.read_text().splitlines()) if failures.exists() else 0
            last_trace = ""
            for stage in ("stage_2", "stage_1"):
                candidate = root / f"{stage}.log"
                if candidate.exists():
                    last_trace = candidate.read_text(encoding="utf-8", errors="replace").rsplit("Traceback (most recent call last)", 1)[-1]
                    break
            retryable = any(message in last_trace for message in (
                "CUBLAS_STATUS_INTERNAL_ERROR", "an illegal instruction was encountered"))
            if training_failure and retryable and attempts < 2:
                initialization = json.loads((root / "initialization.json").read_text())
                command = [sys.executable, "-u", "code/run_full_training.py", "--cuda-launch-blocking", "1"]
                if initialization["from_scratch"]:
                    command.append("--from-scratch")
                with (root / "full_training_recovery_runner.log").open("a", encoding="utf-8") as stream:
                    process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                recovery_process = process
                with failures.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"attempt": attempts + 1, "started_unix": time.time(),
                                             "pid": process.pid, "cuda_launch_blocking": "1",
                                             "reason": last_trace[-1000:]}) + "\n")
                time.sleep(10)
                if process.poll() is not None:
                    print(json.dumps({"recovery_process_exit": process.returncode}), flush=True)
                    break
                continue
        if phase in ("complete", "failed", "stopped") or (root / "STOP_REQUESTED").exists():
            break
        time.sleep(45)


if __name__ == "__main__":
    main()

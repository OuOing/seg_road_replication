"""Watch the active run and retain a portable copy of each best model."""

import hashlib
import io
import json
from pathlib import Path
import time

import torch

from train import save_checkpoint


def backup_model(path):
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    metadata = path.with_name("best_model_only.json")
    portable = path.with_name("best_model_only.pt")
    if metadata.exists() and portable.exists():
        if json.loads(metadata.read_text())["source_checkpoint_sha256"] == digest:
            return
    checkpoint = torch.load(io.BytesIO(content), map_location="cpu")
    payload = {key: checkpoint[key] for key in ("epoch", "model", "args", "metrics", "best_iou")
               if key in checkpoint}
    payload["optimizer_included"] = False
    save_checkpoint(payload, portable)
    record = {"epoch": checkpoint["epoch"], "source_checkpoint_sha256": digest,
              "model_only_sha256": hashlib.sha256(portable.read_bytes()).hexdigest(),
              "bytes": portable.stat().st_size,
              "note": "Portable inference weights; full optimizer resume still uses best.pt or last.pt"}
    metadata.write_text(json.dumps(record, indent=2), encoding="utf-8")


def main():
    root = Path("runs/mass_roads/full_1108")
    signatures = {}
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
        if phase in ("complete", "failed", "stopped"):
            break
        time.sleep(45)


if __name__ == "__main__":
    main()

"""Export a clearly dated snapshot of full-source preparation and training."""

import hashlib
import json
from pathlib import Path
import shutil
import time

from export_research_results import artifact_hash


def main():
    run = Path("runs/mass_roads/full_1108")
    source = Path("data/mass_roads_full")
    output = Path("experiments/results/2026-12-05/full_1108")
    output.mkdir(parents=True, exist_ok=True)
    files = []

    def copy(path, relative):
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        files.append({"path": relative, "sha256": artifact_hash(destination)})

    for split in ("train", "valid", "test"):
        copy(source / "splits" / f"{split}.txt", f"{split}_sources.txt")
    for name in ("initialization.json", "data_audit.json", "source_statistics.json", "source_statistics.csv", "status.json",
                 "locked_model.json", "evaluation.json", "validation.csv", "test.csv", "cuda_execution_change.json",
                 "execution_events.jsonl", "automatic_gpu_recoveries.jsonl"):
        if (run / name).exists():
            copy(run / name, name)
    for stage in ("stage_1", "stage_2"):
        for name in (f"{stage}_command.json", f"{stage}.log"):
            if (run / name).exists():
                copy(run / name, name)
        if (run / stage / "stage_complete.json").exists():
            copy(run / stage / "stage_complete.json", f"{stage}_complete.json")
        if (run / stage / "best_model_only.json").exists():
            copy(run / stage / "best_model_only.json", f"{stage}_model_backup.json")
    manifest_bytes = (source / "manifest.json").read_bytes().replace(b"\r\n", b"\n")
    current_status = json.loads((run / "status.json").read_text())
    snapshot = {"snapshot_unix": time.time(), "phase_at_snapshot": current_status["phase"],
                "training_complete": current_status["phase"] == "complete",
                "source_manifest_sha256_lf": hashlib.sha256(manifest_bytes).hexdigest(),
                "files": files, "hash_policy": "Text normalize CRLF to LF, as in export_research_results",
                "note": "A historical snapshot; data completion does not imply training completion. Weights and images stay local."}
    (output / "snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(json.dumps({"files": len(files), "phase": current_status["phase"]}))


if __name__ == "__main__":
    main()

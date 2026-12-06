"""Export small, auditable research artifacts without data, features or weights."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil

import torch


def artifact_hash(path):
    contents = path.read_bytes()
    if path.suffix in (".json", ".jsonl", ".csv", ".txt", ".log", ".md"):
        contents = contents.replace(b"\r\n", b"\n")
    return hashlib.sha256(contents).hexdigest()


def main():
    destination = Path("experiments/results/2026-12-04/expanded_study")
    destination.mkdir(parents=True, exist_ok=True)
    files = []

    def copy(source, relative):
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files.append({"path": target.relative_to(destination).as_posix(),
                      "bytes": target.stat().st_size,
                      "sha256": artifact_hash(target)})

    expanded = Path("runs/mass_roads/expanded_256")
    for name in ("evaluation.json", "locked_model.json", "status.json", "command.json", "validation.csv", "test.csv", "fixed_cohort_bootstrap.json"):
        copy(expanded / name, Path("segmentation") / name)
    for cohort, root in (
        ("original_geometry", Path("runs/mass_roads/predicted_endpoints_geometry")),
        ("expanded_actual", expanded / "actual_candidates"),
        ("expanded_fixed", expanded / "fixed_candidates"),
    ):
        for name in ("protocol.json", "calibration_lock.json", "calibration_results.json"):
            copy(root / name, Path(cohort) / name)
    for name in ("calibration_split_sensitivity.csv", "matching_radius_sensitivity.csv"):
        copy(Path("runs/mass_roads") / name, Path("sensitivity") / name)
    copy("runs/mass_roads/data_audit.json", Path("data_audit.json"))
    copy("runs/mass_roads/candidate_geometry_audit/summary.json", Path("candidate_geometry_audit.json"))
    topology = Path("runs/mass_roads/topology_comparison")
    for name in ("summary.json", "bootstrap.json"):
        copy(topology / name, Path("topology") / name)
    for model in ("initial", "pcs_on", "pcs_off", "expanded_256"):
        copy(topology / model / "per_tile.csv", Path("topology") / f"{model}_per_tile.csv")
    graph = Path("runs/spacenet/graph_sensitivity")
    for name in ("summary.json", "graph_example.png"):
        copy(graph / name, Path("spacenet_graph_pilot") / name)
    copy("data/spacenet/vector_manifest.json", Path("spacenet_graph_pilot/vector_manifest.json"))
    copy("data/mass_roads_256/splits/train.txt", Path("segmentation/train_256_sources.txt"))
    copy("data/mass_roads_connection_head/splits/train.txt", Path("visual_head/train_64_sources.txt"))
    visual = Path("runs/mass_roads/visual_connection_head")
    if (visual / "status.json").exists():
        for name in ("feature_manifest.json", "results.json", "status.json", "training_history.csv"):
            copy(visual / name, Path("visual_head") / name)
        for path in sorted(visual.glob("*_lock.json")):
            copy(path, Path("visual_head") / path.name)
        for name in ("paired_comparison.json", "connection_diagnostic.png"):
            if (visual / name).exists():
                copy(visual / name, Path("visual_head") / name)
    manifest = {"exported_files": files,
                "sha256_policy": "JSON/JSONL/CSV/TXT/LOG/MD normalize CRLF to LF before hashing; other files hash raw bytes",
                "scope": "Exploratory development results. Test sources have informed subsequent study design.",
                "excluded": ["source imagery", "dense feature caches", "model weights", "full candidate CSVs"]}
    environment = {"python": platform.python_version(), "system": platform.system(),
                   "packages": {name: version(name) for name in (
                       "torch", "numpy", "pillow", "scipy", "scikit-learn", "scikit-image",
                       "networkx", "shapely", "matplotlib", "joblib", "setuptools")},
                   "cuda": torch.version.cuda,
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    environment_path = destination / "environment.json"
    environment_path.write_text(json.dumps(environment, indent=2), encoding="utf-8")
    files.append({"path": "environment.json", "bytes": environment_path.stat().st_size,
                  "sha256": artifact_hash(environment_path)})
    (destination / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {len(files)} artifacts, {sum(row['bytes'] for row in files)} bytes")


if __name__ == "__main__":
    main()

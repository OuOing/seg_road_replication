"""Check file hashes and source separation for the expanded connection study."""

import hashlib
import json
from pathlib import Path

from PIL import Image


def source_ids(root, split):
    path = root / "splits" / f"{split}.txt"
    if not path.exists():
        return set()
    return {name.removeprefix(f"{split}_") for name in path.read_text().split()}


def main():
    roots = {"encoder": Path("data/mass_roads_256"),
             "head": Path("data/mass_roads_connection_head")}
    report = {}
    for name, root in roots.items():
        manifest = json.loads((root / "manifest.json").read_text())
        dimensions = set()
        for record in manifest["files"]:
            path = root / record["path"].replace("\\", "/")
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Hash mismatch: {path}")
            with Image.open(path) as image:
                dimensions.add(image.size)
                image.verify()
        report[name] = {"files_checked": len(manifest["files"]), "image_dimensions": sorted(dimensions),
                        "source_counts": {split: len(source_ids(root, split)) for split in ("train", "valid", "test")}}
    encoder = source_ids(roots["encoder"], "train")
    head = source_ids(roots["head"], "train")
    valid = source_ids(roots["encoder"], "valid")
    test = source_ids(roots["encoder"], "test")
    groups = {"encoder_train": encoder, "head_train": head, "validation": valid, "test": test}
    names = list(groups)
    overlaps = {}
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            overlap = groups[first] & groups[second]
            overlaps[f"{first}_with_{second}"] = len(overlap)
            if overlap:
                raise ValueError(f"Source leakage: {first} with {second}")
    if source_ids(roots["head"], "valid") != valid:
        raise ValueError("Head preparation must reuse the declared validation sources")
    report["source_overlaps"] = overlaps
    report["note"] = "Source identity separation; geographic adjacency and prior test-informed design remain limitations."
    output = Path("runs/mass_roads/data_audit.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

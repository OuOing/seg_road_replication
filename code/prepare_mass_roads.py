"""Download a reproducible Massachusetts Roads training probe from its author."""

import argparse
import hashlib
import json
import random
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


BASE_URL = "https://www.cs.toronto.edu/~vmnih/data/mass_roads"


def download(url, destination):
    if destination.exists():
        return
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                content = response.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(content)
    temporary.replace(destination)


def download_pair(task):
    root, split, name, reuse = task
    stem = f"{split}_{Path(name).stem}"
    records = []
    for remote_folder, local_folder, extension in (
        ("sat", "images", ".tiff"), ("map", "masks", ".tif")
    ):
        remote_name = Path(name).stem + extension
        url = f"{BASE_URL}/{split}/{remote_folder}/{remote_name}"
        destination = root / local_folder / (stem + extension)
        if reuse and not destination.exists():
            cached = reuse / local_folder / destination.name
            if cached.exists():
                shutil.copyfile(cached, destination)
        download(url, destination)
        records.append({
            "split": split, "url": url,
            "path": str(destination.relative_to(root)),
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        })
    print(f"{split}: {name}", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/mass_roads_probe")
    parser.add_argument("--train-count", type=int, default=64)
    parser.add_argument("--valid-count", type=int, default=14)
    parser.add_argument("--test-count", type=int, default=0)
    parser.add_argument("--reuse-dir", type=Path)
    parser.add_argument("--include-train-list", type=Path)
    parser.add_argument("--exclude-train-list", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("workers must be between one and eight")
    root = Path(args.output_dir)
    for directory in ("images", "masks", "splits"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    manifest = {"source": BASE_URL, "seed": args.seed, "files": []}
    for split, count in (("train", args.train_count), ("valid", args.valid_count), ("test", args.test_count)):
        if split == "test" and count == 0:
            continue
        if count <= 0:
            raise ValueError("Sample counts must be positive")
        index_url = f"{BASE_URL}/{split}/sat/index.html"
        with urlopen(index_url, timeout=90) as response:
            index = response.read().decode("utf-8")
        names = sorted(set(re.findall(r'([0-9]+_[0-9]+\.tiff)', index, re.I)))
        if len(names) < count:
            raise ValueError(f"Requested {count} {split} images, found {len(names)}")
        included = []
        excluded = set()
        if split == "train" and args.exclude_train_list:
            excluded = {name.removeprefix("train_") + ".tiff"
                        for name in args.exclude_train_list.read_text().split()}
        if split == "train" and args.include_train_list:
            included = sorted({name.removeprefix("train_") + ".tiff"
                               for name in args.include_train_list.read_text().split()})
            if not set(included) <= set(names) or len(included) > count:
                raise ValueError("Included training sources must exist and fit within train-count")
        if set(included) & excluded:
            raise ValueError("Included and excluded training source IDs overlap")
        remaining = sorted(set(names) - set(included) - excluded)
        if count - len(included) > len(remaining):
            raise ValueError("Too few source images remain after the declared exclusions")
        selected = sorted(included + random.Random(args.seed).sample(remaining, count - len(included)))
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            tasks = [(root, split, name, args.reuse_dir) for name in selected]
            for records in executor.map(download_pair, tasks):
                manifest["files"].extend(records)
        (root / "splits" / f"{split}.txt").write_text(
            "\n".join(f"{split}_{Path(name).stem}" for name in selected) + "\n",
            encoding="utf-8",
        )
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

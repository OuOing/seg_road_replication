"""Decode the complete official sources and record label statistics without filtering."""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

from PIL import Image


def inspect_pair(task):
    root, split, stem = task
    with Image.open(root / "images" / f"{stem}.tiff") as image:
        image.load()
        dimensions = image.size
        extrema = image.convert("RGB").getextrema()
    with Image.open(root / "masks" / f"{stem}.tif") as image:
        image.load()
        mask = image.convert("L")
        if mask.size != dimensions or dimensions != (1500, 1500):
            raise ValueError(f"Unexpected image/mask dimensions: {stem}")
        histogram = mask.histogram()
    pixels = dimensions[0] * dimensions[1]
    return {"split": split, "source": stem, "pixels": pixels,
            "positive_pixels": pixels - histogram[0],
            "positive_fraction": (pixels - histogram[0]) / pixels,
            "fully_white_image": int(all(low == high == 255 for low, high in extrema)),
            "label_values": ",".join(str(index) for index, count in enumerate(histogram) if count)}


def main():
    root = Path("data/mass_roads_full")
    output = Path("runs/mass_roads/full_1108")
    tasks = [(root, split, stem) for split in ("train", "valid", "test")
             for stem in (root / "splits" / f"{split}.txt").read_text().split()]
    if len(tasks) != 1171:
        raise ValueError("Expected all 1171 source pairs")
    with ThreadPoolExecutor(max_workers=4) as executor:
        records = list(executor.map(inspect_pair, tasks))
    with (output / "source_statistics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"decoded_source_pairs": len(records), "splits": {},
               "policy": "Decode and describe only; no sources are filtered and no parameters selected from these statistics"}
    for split in ("train", "valid", "test"):
        cohort = [row for row in records if row["split"] == split]
        summary["splits"][split] = {
            "sources": len(cohort),
            "positive_fraction": sum(row["positive_pixels"] for row in cohort) / sum(row["pixels"] for row in cohort),
            "fully_white_images": sum(row["fully_white_image"] for row in cohort),
            "label_values": sorted({int(value) for row in cohort for value in row["label_values"].split(",")}),
        }
    (output / "source_statistics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

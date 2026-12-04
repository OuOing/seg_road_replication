"""Create paired, nonoverlapping road tiles while preserving source splits."""

import argparse
import json
from pathlib import Path

from PIL import Image

from dataset import collect_image_mask_pairs, select_pairs_from_list


def prepare_tiles(source, output, tile_size=500, split_names=("train", "valid")):
    source = Path(source)
    output = Path(output)
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    pairs = collect_image_mask_pairs(source / "images", source / "masks")
    splits = {
        split: select_pairs_from_list(pairs, source / "splits" / f"{split}.txt")
        for split in split_names
    }
    seen_names = set()
    for split, selected in splits.items():
        names = {image.stem.removeprefix(f"{split}_") for image, _ in selected}
        if seen_names & names:
            raise ValueError("Source splits overlap")
        seen_names.update(names)
    for folder in ("images", "masks", "splits"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    manifest = []
    for split, selected in splits.items():
        tile_names = []
        for image_path, mask_path in selected:
            with Image.open(image_path) as image_file, Image.open(mask_path) as mask_file:
                image = image_file.convert("RGB")
                mask = mask_file.convert("L")
            if image.size != mask.size:
                raise ValueError(f"Image/mask dimensions differ: {image_path}")
            width, height = image.size
            if width % tile_size or height % tile_size:
                raise ValueError(f"Image dimensions must be divisible by tile_size: {image_path}")
            for top in range(0, height, tile_size):
                for left in range(0, width, tile_size):
                    name = f"{image_path.stem}_y{top}_x{left}"
                    bounds = (left, top, left + tile_size, top + tile_size)
                    for folder, content in (("images", image), ("masks", mask)):
                        destination = output / folder / f"{name}.png"
                        temporary = destination.with_suffix(".png.part")
                        content.crop(bounds).save(temporary, format="PNG")
                        temporary.replace(destination)
                    tile_names.append(name)
                    manifest.append({"source": image_path.name, "split": split,
                                     "tile": name, "bounds": bounds})
        (output / "splits" / f"{split}.txt").write_text(
            "\n".join(tile_names) + "\n", encoding="utf-8"
        )
        print(f"{split}: {len(selected)} source images, {len(tile_names)} tiles", flush=True)
    (output / "manifest.json").write_text(
        json.dumps({"tile_size": tile_size, "source": str(source), "tiles": manifest}, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default="data/mass_roads_probe")
    parser.add_argument("--output-dir", default="data/mass_roads_tiles")
    parser.add_argument("--tile-size", type=int, default=500)
    parser.add_argument("--splits", nargs="+", choices=("train", "valid", "test"), default=("train", "valid"))
    args = parser.parse_args()
    prepare_tiles(args.source_dir, args.output_dir, args.tile_size, args.splits)


if __name__ == "__main__":
    main()

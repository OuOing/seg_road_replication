"""Generate road-connection candidates from predictions before assigning labels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.draw import line
from skimage.morphology import skeletonize
import torch

from dataset import RoadDataset, collect_image_mask_pairs, select_pairs_from_list
from device import select_device
from model import SegRoad
from route_diagnostic import STRUCTURE, score_pairs
from route_confidence import NEIGHBORS_8


def endpoint_direction(skeleton, start, maximum_steps=16):
    previous = None
    current = start
    steps = 0
    if not skeleton[start]:
        return np.zeros(2), steps
    for _ in range(maximum_steps):
        neighbors = []
        for row_offset, column_offset in NEIGHBORS_8:
            point = (current[0] + row_offset, current[1] + column_offset)
            if (0 <= point[0] < skeleton.shape[0] and 0 <= point[1] < skeleton.shape[1]
                    and point != previous and skeleton[point]):
                neighbors.append(point)
        if len(neighbors) != 1:
            break
        previous, current = current, neighbors[0]
        steps += 1
    outward = np.array(start, dtype=float) - np.array(current, dtype=float)
    norm = np.linalg.norm(outward)
    return outward / norm if norm else outward, steps


def predicted_pairs(probability, generator, threshold=.7, maximum=64):
    skeleton = skeletonize(probability >= threshold)
    degree = ndimage.convolve(skeleton.astype(np.uint8), STRUCTURE) - skeleton
    points = np.argwhere(skeleton & (degree == 1))
    height, width = probability.shape
    points = points[(points[:, 0] >= 16) & (points[:, 0] < height - 16)
                    & (points[:, 1] >= 16) & (points[:, 1] < width - 16)]
    candidates = []
    for index, start in enumerate(points):
        for end in points[index + 1:]:
            distance_squared = int(np.square(start - end).sum())
            if 32 ** 2 <= distance_squared <= 160 ** 2:
                candidates.append((tuple(start), tuple(end)))
    if len(candidates) > maximum:
        indices = sorted(generator.choice(len(candidates), maximum, replace=False))
        candidates = [candidates[index] for index in indices]
    return candidates


def reference_labels(target, candidates, radii=(8,)):
    truth_components, count = ndimage.label(target, structure=STRUCTURE)
    distance, nearest = ndimage.distance_transform_edt(~target, return_indices=True)
    point_information = {}
    for point in {point for pair in candidates for point in pair}:
        component = int(truth_components[tuple(nearest[:, point[0], point[1]])]) if count else 0
        point_information[point] = (float(distance[point]), component)
    result = {}
    for radius in radii:
        labels = []
        for start, end in candidates:
            start_distance, start_component = point_information[start]
            end_distance, end_component = point_information[end]
            start_matched = bool(start_component and start_distance <= radius)
            end_matched = bool(end_component and end_distance <= radius)
            label = int(start_matched and end_matched and start_component == end_component)
            labels.append((label, start_matched, end_matched))
        result[radius] = labels
    return result


def labeled_candidates(probability, pcs, target, candidates):
    predicted_components, _ = ndimage.label(probability >= .7, structure=STRUCTURE)
    skeleton = skeletonize(probability >= .7)
    directions = {point: endpoint_direction(skeleton, point)
                  for candidate in candidates for point in candidate}
    truth = reference_labels(target, candidates)[8]
    pairs = [(start, end, label) for (start, end), (label, _, _) in zip(candidates, truth)]
    records = score_pairs(probability, pairs)
    for record, (start, end, _), (_, start_matched, end_matched) in zip(records, pairs, truth):
        rows, columns = line(*start, *end)
        direction = np.array(end, dtype=float) - np.array(start, dtype=float)
        direction /= np.linalg.norm(direction)
        first_direction, first_steps = directions[start]
        second_direction, second_steps = directions[end]
        record.update({
            "start_matched": int(start_matched), "end_matched": int(end_matched),
            "pred_connected": int(bool(predicted_components[start]) and predicted_components[start] == predicted_components[end]),
            "distance": float(np.linalg.norm(np.array(start) - np.array(end))),
            "pcs_line_mean": float(pcs[:, rows, columns].max(axis=0).mean()),
            "minimum_alignment": float(min(np.dot(first_direction, direction), np.dot(second_direction, -direction))),
            "minimum_trace_steps": min(first_steps, second_steps),
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/mass_roads/autonomous/pcs_on/best.pt")
    parser.add_argument("--data-dir", default="data/mass_roads_tiles")
    parser.add_argument("--output-dir", default="runs/mass_roads/predicted_endpoints")
    parser.add_argument("--candidate-dir", type=Path,
                        help="Optionally reuse previously exported endpoint coordinates for a paired model audit.")
    args = parser.parse_args()
    root = Path(args.data_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = select_device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = SegRoad(model_size="s").to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    generator = np.random.default_rng(42)
    summary = {"checkpoint": args.checkpoint,
               "sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
               "prediction_threshold": .7, "match_radius": 8, "seed": 42, "splits": {}}
    summary["candidate_coordinates_from"] = str(args.candidate_dir) if args.candidate_dir else "current predictions"
    all_pairs = collect_image_mask_pairs(root / "images", root / "masks")
    with torch.no_grad():
        for split in ("valid", "test"):
            fixed_candidates = {}
            if args.candidate_dir:
                with (args.candidate_dir / f"{split}_pairs.csv").open(newline="", encoding="utf-8") as stream:
                    for row in csv.DictReader(stream):
                        start = (int(float(row["start_row"])), int(float(row["start_column"])))
                        end = (int(float(row["end_row"])), int(float(row["end_column"])))
                        fixed_candidates.setdefault(row["tile"], []).append((start, end))
            pairs = select_pairs_from_list(all_pairs, root / "splits" / f"{split}.txt")
            dataset = RoadDataset(pairs, augment=False)
            records = []
            nonempty = 0
            for index in range(len(dataset)):
                image, mask, _ = dataset[index]
                segmentation, pcs = model(torch.from_numpy(image).unsqueeze(0).to(device))
                probability = torch.sigmoid(segmentation)[0, 0].cpu().numpy()
                pcs_probability = torch.sigmoid(pcs)[0].cpu().numpy()
                if args.candidate_dir:
                    candidates = fixed_candidates.get(dataset.pairs[index][0].stem, [])
                else:
                    candidates = predicted_pairs(probability, generator)
                nonempty += bool(candidates)
                for record in labeled_candidates(probability, pcs_probability, mask[0] >= .5, candidates):
                    record["tile"] = dataset.pairs[index][0].stem
                    record["source"] = record["tile"].rsplit("_y", 1)[0]
                    records.append(record)
                if (index + 1) % 20 == 0:
                    print(f"{split}: {index + 1}/{len(dataset)} tiles, {len(records)} candidates", flush=True)
            if not records:
                raise ValueError(f"No candidates in {split}")
            with (output / f"{split}_pairs.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            summary["splits"][split] = {
                "tiles": len(dataset), "nonempty_tiles": nonempty, "pairs": len(records),
                "positive_fraction": float(np.mean([row["label"] for row in records])),
                "both_endpoints_matched_fraction": float(np.mean([row["start_matched"] and row["end_matched"] for row in records])),
                "predicted_disconnected_pairs": sum(not row["pred_connected"] for row in records),
            }
    (output / "protocol.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

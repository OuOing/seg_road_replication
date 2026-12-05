"""Evaluate clDice and explicitly defined local skeleton path similarity."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import torch

from dataset import RoadDataset, collect_image_mask_pairs, select_pairs_from_list
from device import select_device
from model import SegRoad


def skeleton_graph(skeleton):
    coordinates = np.argwhere(skeleton)
    index = np.full(skeleton.shape, -1, dtype=np.int64)
    index[skeleton] = np.arange(len(coordinates))
    first_nodes, second_nodes, lengths = [], [], []
    height, width = skeleton.shape
    for row_offset, column_offset in ((0, 1), (1, -1), (1, 0), (1, 1)):
        top, bottom = max(0, -row_offset), min(height, height - row_offset)
        left, right = max(0, -column_offset), min(width, width - column_offset)
        first = index[top:bottom, left:right].ravel()
        second = index[top + row_offset:bottom + row_offset, left + column_offset:right + column_offset].ravel()
        selected = (first >= 0) & (second >= 0)
        first_nodes.extend((first[selected], second[selected]))
        second_nodes.extend((second[selected], first[selected]))
        length = np.hypot(row_offset, column_offset)
        lengths.extend((np.full(selected.sum(), length), np.full(selected.sum(), length)))
    graph = sparse.coo_matrix((np.concatenate(lengths),
                               (np.concatenate(first_nodes), np.concatenate(second_nodes))),
                              shape=(len(coordinates), len(coordinates))).tocsr()
    return coordinates, graph


def control_pairs(skeleton, coordinates, generator, maximum=32):
    if len(coordinates) < 2:
        return np.empty((0, 2), dtype=int)
    components, _ = ndimage.label(skeleton, structure=np.ones((3, 3)))
    pairs = []
    seen = set()
    for first, second in generator.integers(len(coordinates), size=(4000, 2)):
        key = tuple(sorted((int(first), int(second))))
        if first == second or key in seen:
            continue
        seen.add(key)
        start, end = coordinates[first], coordinates[second]
        distance_squared = int(np.square(start - end).sum())
        if (32 ** 2 <= distance_squared <= 160 ** 2
                and components[tuple(start)] == components[tuple(end)]):
            pairs.append((first, second))
        if len(pairs) == maximum:
            break
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def pair_distances(graph, pairs):
    starts, inverse = np.unique(pairs[:, 0], return_inverse=True)
    distances = dijkstra(graph, directed=False, indices=starts)
    return distances[inverse, pairs[:, 1]]


def directional_score(reference_skeleton, reference_coordinates, reference_graph,
                      prediction_coordinates, prediction_graph, seed, maximum=32):
    pairs = control_pairs(reference_skeleton, reference_coordinates, np.random.default_rng(seed), maximum)
    if not len(pairs):
        return 0.0, 0
    reference_length = pair_distances(reference_graph, pairs)
    if not len(prediction_coordinates):
        return 0.0, len(pairs)
    distances, matched = cKDTree(prediction_coordinates).query(reference_coordinates[pairs])
    valid = np.all(distances <= 4, axis=1)
    scores = np.zeros(len(pairs))
    if valid.any():
        prediction_length = pair_distances(prediction_graph, matched[valid])
        scores[valid] = 1 - np.minimum(1, np.abs(prediction_length - reference_length[valid]) / reference_length[valid])
    return float(scores.sum()), len(pairs)


def mask_topology(prediction, target, seed=42, maximum=32):
    predicted_skeleton = skeletonize(prediction)
    target_skeleton = skeletonize(target)
    predicted_coordinates, predicted_graph = skeleton_graph(predicted_skeleton)
    target_coordinates, target_graph = skeleton_graph(target_skeleton)
    forward_sum, forward_count = directional_score(
        target_skeleton, target_coordinates, target_graph, predicted_coordinates, predicted_graph, seed, maximum)
    reverse_sum, reverse_count = directional_score(
        predicted_skeleton, predicted_coordinates, predicted_graph, target_coordinates, target_graph, seed + 100000, maximum)
    return {
        "predicted_skeleton_overlap": int((predicted_skeleton & target).sum()),
        "predicted_skeleton_pixels": int(predicted_skeleton.sum()),
        "target_skeleton_overlap": int((target_skeleton & prediction).sum()),
        "target_skeleton_pixels": int(target_skeleton.sum()),
        "forward_score_sum": forward_sum, "forward_pairs": forward_count,
        "reverse_score_sum": reverse_sum, "reverse_pairs": reverse_count,
    }


def aggregate_topology(records):
    totals = {key: sum(row[key] for row in records) for key in records[0] if key != "tile"}
    precision = totals["predicted_skeleton_overlap"] / max(1, totals["predicted_skeleton_pixels"])
    recall = totals["target_skeleton_overlap"] / max(1, totals["target_skeleton_pixels"])
    forward = totals["forward_score_sum"] / max(1, totals["forward_pairs"])
    reverse = totals["reverse_score_sum"] / max(1, totals["reverse_pairs"])
    return {"cldice": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "centerline_precision": precision, "centerline_recall": recall,
            "forward_path_similarity": forward, "reverse_path_similarity": reverse,
            "bidirectional_path_similarity": 2 * forward * reverse / (forward + reverse) if forward + reverse else 0,
            "totals": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--data-dir", default="data/mass_roads_tiles")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    root = Path(args.data_dir)
    pairs = select_pairs_from_list(collect_image_mask_pairs(root / "images", root / "masks"), root / "splits/test.txt")
    dataset = RoadDataset(pairs, augment=False)
    device = select_device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = SegRoad(model_size="s").to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    records = []
    with torch.no_grad():
        for index in range(len(dataset)):
            image, mask, _ = dataset[index]
            output, _ = model(torch.from_numpy(image).unsqueeze(0).to(device))
            prediction = torch.sigmoid(output)[0, 0].cpu().numpy() >= args.threshold
            metrics = mask_topology(prediction, mask[0] >= .5, seed=42 + index)
            metrics["tile"] = dataset.pairs[index][0].stem
            records.append(metrics)
            if (index + 1) % 25 == 0:
                print(f"{index + 1}/{len(dataset)} tiles", flush=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_tile.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"checkpoint": args.checkpoint, "threshold": args.threshold, "tiles": len(records),
               "protocol": "clDice plus local bidirectional skeleton path similarity; not official APLS/TOPO",
               "pairs_per_direction_per_tile": 32, "match_radius": 4, "neighbor_count": 8,
               **aggregate_topology(records)}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

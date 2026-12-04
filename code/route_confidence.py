"""Score the strongest bottleneck path between two road-map pixels."""

import argparse
import heapq

import numpy as np


NEIGHBORS_4 = ((-1, 0), (0, -1), (0, 1), (1, 0))
NEIGHBORS_8 = NEIGHBORS_4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def route_score(probabilities, start, end, connectivity=4):
    """Return the highest threshold at which start and end remain connected.

    Each pixel is a graph node weighted by its road probability. The score of
    a path is its lowest pixel weight, including the endpoints.
    """
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or not probabilities.size:
        raise ValueError("probabilities must be a nonempty 2D array")
    if not np.issubdtype(probabilities.dtype, np.number) or not np.isrealobj(probabilities):
        raise ValueError("probabilities must contain real numbers")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities must be finite")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be in [0, 1]")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    height, width = probabilities.shape
    for point in (start, end):
        if len(point) != 2 or any(not isinstance(value, (int, np.integer)) for value in point):
            raise ValueError("start and end must be (row, column) integer pairs")
        row, column = point
        if not (0 <= row < height and 0 <= column < width):
            raise ValueError("start and end must be inside the probability map")

    neighbors = NEIGHBORS_4 if connectivity == 4 else NEIGHBORS_8
    best = np.full(probabilities.shape, -1.0, dtype=np.float64)
    start_score = float(probabilities[start])
    best[start] = start_score
    frontier = [(-start_score, start)]

    while frontier:
        negative_score, (row, column) = heapq.heappop(frontier)
        score = -negative_score
        if score < best[row, column]:
            continue
        if (row, column) == tuple(end):
            return score

        for row_offset, column_offset in neighbors:
            next_row = row + row_offset
            next_column = column + column_offset
            if not (0 <= next_row < height and 0 <= next_column < width):
                continue
            candidate = min(score, float(probabilities[next_row, next_column]))
            if candidate > best[next_row, next_column]:
                best[next_row, next_column] = candidate
                heapq.heappush(frontier, (-candidate, (next_row, next_column)))

    raise RuntimeError("Every pair of pixels should have a path on the full grid")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probability-npy", required=True)
    parser.add_argument("--start-row", type=int, required=True)
    parser.add_argument("--start-column", type=int, required=True)
    parser.add_argument("--end-row", type=int, required=True)
    parser.add_argument("--end-column", type=int, required=True)
    parser.add_argument("--connectivity", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()

    probabilities = np.load(args.probability_npy, allow_pickle=False)
    start = (args.start_row, args.start_column)
    end = (args.end_row, args.end_column)
    path_score = route_score(probabilities, start, end, args.connectivity)
    endpoint_score = min(float(probabilities[start]), float(probabilities[end]))
    print(f"endpoint_score={endpoint_score:.6f}")
    print(f"route_score={path_score:.6f}")


if __name__ == "__main__":
    main()

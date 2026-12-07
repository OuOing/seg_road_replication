"""Distinguish endpoint reachability from support for a saved, specific path."""

import numpy as np
from scipy import ndimage
from skimage.graph import route_through_array


STRUCTURE = np.ones((3, 3), dtype=np.uint8)


def local_widest_shortest_path(probability, start, end, margin=32):
    probability = np.asarray(probability)
    if probability.ndim != 2 or not probability.size or not np.isfinite(probability).all():
        raise ValueError("Expected a finite nonempty probability map")
    if probability.min() < 0 or probability.max() > 1:
        raise ValueError("Scores must be within [0,1]")
    for point in (start, end):
        if len(point) != 2 or any(not isinstance(v, (int, np.integer)) for v in point):
            raise ValueError("Endpoints must be integer row,column pairs")
        if any(v < 0 or v >= bound for v, bound in zip(point, probability.shape)):
            raise ValueError("Endpoint outside map")
    top = int(max(0, min(start[0], end[0]) - margin))
    left = int(max(0, min(start[1], end[1]) - margin))
    bottom = int(min(probability.shape[0], max(start[0], end[0]) + margin + 1))
    right = int(min(probability.shape[1], max(start[1], end[1]) + margin + 1))
    local = probability[top:bottom, left:right]
    first = (start[0] - top, start[1] - left)
    last = (end[0] - top, end[1] - left)
    values = np.unique(local)
    low, high = 0, int(np.searchsorted(values, min(local[first], local[last]), side="right")) - 1
    while low < high:
        middle = (low + high + 1) // 2
        labels, _ = ndimage.label(local >= values[middle], structure=STRUCTURE)
        if labels[first] != 0 and labels[first] == labels[last]:
            low = middle
        else:
            high = middle - 1
    bottleneck = float(values[low])
    costs = np.where(local >= bottleneck, 1.0, np.inf)
    path, length = route_through_array(costs, first, last, fully_connected=True, geometric=True)
    path = np.asarray(path, dtype=np.int32) + [top, left]
    if not np.isfinite(length) or float(probability[tuple(path.T)].min()) != bottleneck:
        raise RuntimeError("Reconstructed path does not attain its claimed bottleneck")
    return path, bottleneck, (top, left, bottom, right)


def path_geometry(path, target, endpoint_radius=8, support_radius=4, distances=None):
    path = np.asarray(path, dtype=np.int32)
    target = np.asarray(target, dtype=bool)
    if len(path) == 0 or path.ndim != 2 or path.shape[1] != 2:
        raise ValueError("A path must contain row,column points")
    if np.any(path < 0) or np.any(path >= np.array(target.shape)):
        raise ValueError("Path outside target")
    distance = distances if distances is not None else (ndimage.distance_transform_edt(~target) if target.any() else np.full(target.shape, np.inf))
    if distance.shape != target.shape:
        raise ValueError("Distance field shape differs from target")
    sampled = distance[tuple(path.T)]
    interior = ((np.linalg.norm(path - path[0], axis=1) > endpoint_radius)
                & (np.linalg.norm(path - path[-1], axis=1) > endpoint_radius))
    inside = sampled[interior]
    steps = np.diff(path.astype(float), axis=0)
    return {"points": len(path), "length_pixels": float(np.linalg.norm(steps, axis=1).sum()),
            "full_on_road_points": int((sampled == 0).sum()),
            "full_supported_points": int((sampled <= support_radius).sum()),
            "full_support_fraction": float((sampled <= support_radius).mean()),
            "interior_points": int(interior.sum()),
            "interior_on_road_points": int((inside == 0).sum()),
            "interior_supported_points": int((inside <= support_radius).sum()),
            "interior_support_fraction": float((inside <= support_radius).mean()) if len(inside) else None,
            "maximum_distance_to_road": float(sampled.max()) if target.any() else None,
            "start_distance_to_road": float(sampled[0]) if target.any() else None,
            "end_distance_to_road": float(sampled[-1]) if target.any() else None}

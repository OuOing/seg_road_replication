"""Measure fixed-node path sensitivity on SpaceNet road-vector samples."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random

import networkx as nx
import numpy as np
from shapely import wkt


def road_graph(geometries):
    graph = nx.Graph()
    for text in geometries:
        geometry = wkt.loads(text)
        if geometry.is_empty:
            continue
        lines = list(geometry.geoms) if geometry.geom_type == "MultiLineString" else [geometry]
        for segment in lines:
            if segment.geom_type != "LineString":
                raise ValueError("Only road LineString geometries are supported")
            points = [tuple(round(float(value), 2) for value in point[:2]) for point in segment.coords]
            for first, second in zip(points, points[1:]):
                length = math.dist(first, second)
                if length:
                    previous = graph.get_edge_data(first, second, {}).get("length", math.inf)
                    graph.add_edge(first, second, length=min(previous, length))
    return graph


def critical_bridge(graph):
    best_edge = None
    most_pairs = -1
    for edge in sorted(nx.bridges(graph)):
        modified = graph.copy()
        modified.remove_edge(*edge)
        size = len(nx.node_connected_component(modified, edge[0]))
        affected_pairs = size * (len(graph) - size)
        if affected_pairs > most_pairs:
            best_edge, most_pairs = edge, affected_pairs
    return best_edge


def path_similarity(reference, prediction, pairs):
    scores = []
    disconnected = 0
    for first, second in pairs:
        true_length = nx.shortest_path_length(reference, first, second, weight="length")
        try:
            length = nx.shortest_path_length(prediction, first, second, weight="length")
            score = 1 - min(1, abs(length - true_length) / true_length)
        except nx.NetworkXNoPath:
            score = 0
            disconnected += 1
        scores.append(score)
    return {"path_similarity": float(np.mean(scores)),
            "disconnected_fraction": disconnected / len(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", default="data/spacenet/khartoum_sample_roads.csv")
    parser.add_argument("--output-dir", default="runs/spacenet/graph_sensitivity")
    args = parser.parse_args()
    path = Path(args.labels_csv)
    with path.open(newline="", encoding="utf-8") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            groups.setdefault(row["ImageId"], []).append(row["WKT_Pix"])
    generator = random.Random(42)
    results = []
    example = None
    for image, geometries in sorted(groups.items()):
        complete = road_graph(geometries)
        if not complete:
            continue
        graph = complete.subgraph(max(nx.connected_components(complete), key=len)).copy()
        if len(graph) < 2:
            continue
        nodes = sorted(graph.nodes)
        pairs = [tuple(generator.sample(nodes, 2)) for _ in range(100)]
        bridge = critical_bridge(graph)
        if bridge is None:
            results.append({"image": image, "nodes": len(graph), "critical_bridge": None})
            continue
        variants = {"critical_bridge": bridge, "random_edge": generator.choice(sorted(graph.edges))}
        alternatives = [edge for edge in sorted(graph.edges) if set(edge) != set(bridge)]
        if alternatives:
            bridge_length = graph.edges[bridge]["length"]
            matched = min(alternatives, key=lambda edge: abs(graph.edges[edge]["length"] - bridge_length))
            variants["length_matched_edge"] = matched
        total_length = sum(data["length"] for _, _, data in graph.edges(data=True))
        record = {"image": image, "nodes": len(graph), "edges": graph.number_of_edges(),
                  "full_graph_components": nx.number_connected_components(complete),
                  "pairs": len(pairs), "identity": path_similarity(graph, graph, pairs)}
        for name, edge in variants.items():
            modified = graph.copy()
            modified.remove_edge(*edge)
            record[name] = {"removed_edge": edge,
                            "removed_length_fraction": graph.edges[edge]["length"] / total_length,
                            **path_similarity(graph, modified, pairs)}
        results.append(record)
        if example is None and len(graph) >= 20:
            example = (image, graph, bridge)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = {"source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "protocol": "Fixed GT nodes, largest component, one-edge deletion, seed 42; not official APLS",
               "images": results}
    for name in ("critical_bridge", "random_edge", "length_matched_edge"):
        included = [row[name] for row in results if isinstance(row.get(name), dict)]
        summary[name] = {"images": len(included),
                         **{key: float(np.mean([row[key] for row in included])) if included else None
                            for key in ("path_similarity", "disconnected_fraction", "removed_length_fraction")}}
    larger = [row for row in results if row["nodes"] >= 20 and isinstance(row.get("critical_bridge"), dict)]
    summary["descriptive_larger_graph_subgroup"] = {
        "minimum_nodes": 20, "count": len(larger),
        "note": "Descriptive size subgroup added after observing sparse samples; all-image results retained",
        "scores": {
            name: {key: float(np.mean([row[name][key] for row in larger])) if larger else None
                   for key in ("path_similarity", "disconnected_fraction", "removed_length_fraction")}
            for name in ("critical_bridge", "random_edge", "length_matched_edge")
        }}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if example:
        os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/matplotlib-cache").resolve()))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        image, graph, edge = example
        figure, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
        for axis, removed in zip(axes, (False, True)):
            edges = [pair for pair in graph.edges if not removed or set(pair) != set(edge)]
            axis.add_collection(LineCollection(edges, colors="#4b5563", linewidths=1))
            axis.plot(*np.array(edge).T, color="#dc2626", linewidth=3,
                      linestyle="--" if removed else "-")
            axis.autoscale()
            axis.set_aspect("equal")
            axis.invert_yaxis()
            axis.set_title("Largest reference component" if not removed else "Bridge removed (dashed red)")
            axis.set(xlabel="Pixel x", ylabel="Pixel y")
        figure.suptitle(image)
        figure.savefig(output / "graph_example.png", dpi=180)
        plt.close(figure)
    print(json.dumps({name: summary[name] for name in ("critical_bridge", "random_edge", "length_matched_edge")}, indent=2))


if __name__ == "__main__":
    main()

"""Describe validation graphs and render one attributed ground-truth overlay."""

import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("runs/matplotlib-cache").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
from PIL import Image


def main():
    root = Path("data/wildroad_validation")
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["coordinate_order"] = "row, column"
    manifest["coordinate_reference_git_blob"] = "4593d7d335d50b476bf9ccb25aaf01df08ef3e20"
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    output = Path("experiments/results/2026-12-05/wildroad_validation")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    first_graph = None
    for source in manifest["sources"]:
        data = json.loads((root / "graphs_json" / f"{source['source']}.json").read_text())
        if data["coordinate_order"] != "row, column":
            data["coordinate_order"] = "row, column"
            (root / "graphs_json" / f"{source['source']}.json").write_text(json.dumps(data), encoding="utf-8")
        nodes, edges = data["nodes"], data["edges"]
        graph = nx.Graph()
        graph.add_nodes_from(range(len(nodes)))
        graph.add_edges_from(edges)
        outside = [point for point in nodes if not (0 <= point[0] < source["height"] and 0 <= point[1] < source["width"])]
        components = sorted((len(component) for component in nx.connected_components(graph)), reverse=True)
        records.append({"source": source["source"], "width": source["width"], "height": source["height"],
                        "nodes": len(nodes), "edges": len(edges), "components": len(components),
                        "largest_component_nodes": components[0] if components else 0,
                        "endpoints": sum(degree == 1 for _, degree in graph.degree()),
                        "junctions": sum(degree >= 3 for _, degree in graph.degree()),
                        "isolated_nodes": sum(degree == 0 for _, degree in graph.degree()),
                        "edge_length_pixels": sum(math.dist(nodes[a], nodes[b]) for a, b in edges),
                        "outside_image_nodes": len(outside)})
        if first_graph is None:
            first_graph = (source, nodes, edges)
    with (output / "source_graph_statistics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"data_manifest": manifest, "coordinate_order": "row, column",
               "coordinate_reference_url": "https://github.com/xiaofei-guan/MaGRoad/blob/main/wildroad/preprocess_data/script/crop_patch_from_pickle_parallel.py#L123",
               "coordinate_reference_git_blob": "4593d7d335d50b476bf9ccb25aaf01df08ef3e20",
               "sources": len(records), "nodes": sum(row["nodes"] for row in records),
               "edges": sum(row["edges"] for row in records),
               "outside_image_nodes": sum(row["outside_image_nodes"] for row in records),
               "policy": "Retain original graph geometry, including out-of-image vertices; no clipping, model predictions or test data",
               "attribution": "WildRoad, Guan et al., https://arxiv.org/abs/2512.10416; dataset card CC BY 4.0"}
    (output / "inspection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    source, nodes, edges = first_graph
    path = next(path for path in (root / "raw").glob(f"{source['source']}.*") if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
    with Image.open(path) as image:
        preview = image.convert("RGB")
        preview.thumbnail((1200, 1200))
    width, height = preview.size
    scale_x, scale_y = width / source["width"], height / source["height"]
    segments = [[(nodes[a][1] * scale_x, nodes[a][0] * scale_y),
                 (nodes[b][1] * scale_x, nodes[b][0] * scale_y)] for a, b in edges]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    for axis in axes:
        axis.imshow(preview)
        axis.set_axis_off()
    axes[0].set_title(f"WildRoad validation: {source['source']}")
    axes[1].add_collection(LineCollection(segments, colors="#ff4c35", linewidths=1.2))
    axes[1].set_title("Ground-truth graph overlay; no model prediction")
    figure.suptitle("Source: WildRoad / Guan et al. / CC BY 4.0. Resized for inspection.", fontsize=10)
    figure.savefig(output / "ground_truth_preview.jpg", dpi=120, pil_kwargs={"quality": 85})
    plt.close(figure)
    print(json.dumps({key: summary[key] for key in ("sources", "nodes", "edges", "outside_image_nodes")}))


if __name__ == "__main__":
    main()

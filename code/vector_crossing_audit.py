"""Audit unnoded segment intersections without rewriting vector annotations."""

import csv
import hashlib
import json
from pathlib import Path
import time

import networkx as nx
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import LineString
from shapely.strtree import STRtree


def crossing_pairs(graph):
    nodes, edges = graph["nodes"], graph["edges"]
    network = nx.Graph()
    network.add_nodes_from(range(len(nodes)))
    network.add_edges_from(edges)
    components = {node: index for index, group in enumerate(nx.connected_components(network)) for node in group}
    lines = [LineString([(nodes[a][1], nodes[a][0]), (nodes[b][1], nodes[b][0])]) for a, b in edges]
    tree = STRtree(lines)
    records = []
    for i, line in enumerate(lines):
        for raw_j in sorted(tree.query(line, predicate="intersects")):
            j = int(raw_j)
            if j <= i or set(edges[i]) & set(edges[j]):
                continue
            intersection = line.intersection(lines[j])
            record = {"first_edge": i, "second_edge": j, "intersection_type": intersection.geom_type,
                      "same_vector_component": components[edges[i][0]] == components[edges[j][0]],
                      "intersection_wkt": intersection.wkt, "two_line_raster_merged": None}
            if intersection.geom_type == "Point":
                left, top = int(np.floor(intersection.x)) - 32, int(np.floor(intersection.y)) - 32
                canvas = Image.new("L", (64, 64))
                draw = ImageDraw.Draw(canvas)
                for a, b in (edges[i], edges[j]):
                    draw.line([(round(nodes[a][1]-left), round(nodes[a][0]-top)),
                               (round(nodes[b][1]-left), round(nodes[b][0]-top))], fill=255, width=1)
                _, count = ndimage.label(np.asarray(canvas)>0, structure=np.ones((3,3)))
                record["two_line_raster_merged"] = count == 1
            records.append(record)
    return records


def main():
    started = time.monotonic()
    root = Path("data/wildroad_validation")
    output = Path("experiments/results/2026-12-07/vector_crossings")
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root/"manifest.json").read_text())
    all_rows, by_source, hashes = [], [], []
    for source in sorted(manifest["sources"], key=lambda x:x["source"]):
        if time.monotonic()-started>600:
            raise TimeoutError("Declared ten minute audit limit exceeded")
        path = root/"graphs_json"/(source["source"]+".json")
        graph = json.loads(path.read_text())
        rows = [{"source":source["source"],**row} for row in crossing_pairs(graph)]
        all_rows.extend(rows)
        by_source.append({"source":source["source"],"nodes":len(graph["nodes"]),"edges":len(graph["edges"]),
                          "unnoded_intersecting_edge_pairs":len(rows),
                          "different_component_pairs":sum(not r["same_vector_component"] for r in rows)})
        hashes.append({"source":source["source"],"graph_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    names=["source","first_edge","second_edge","intersection_type","same_vector_component","intersection_wkt","two_line_raster_merged"]
    with (output/"per_crossing.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=names)
        writer.writeheader();writer.writerows(all_rows)
    summary={"sources":len(by_source),"nodes":sum(x["nodes"] for x in by_source),"edges":sum(x["edges"] for x in by_source),
             "unnoded_intersecting_edge_pairs":len(all_rows),
             "different_vector_component_pairs":sum(not r["same_vector_component"] for r in all_rows),
             "point_crossings_raster_merged":sum(r["two_line_raster_merged"] is True for r in all_rows),
             "scope":"Annotation geometry audit only; not bridge truth, annotation-error diagnosis or model false-shortcut rate",
             "per_source":by_source,"input_hashes":hashes,"wall_seconds":time.monotonic()-started}
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k not in ('per_source','input_hashes')}),flush=True)


if __name__=="__main__":
    main()

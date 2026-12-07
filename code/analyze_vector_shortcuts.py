"""Measure controlled junction insertion damage on every observed crossing."""

import csv
import json
from pathlib import Path

import networkx as nx
import numpy as np
from shapely import wkt


def weighted_graph(graph):
    network = nx.Graph()
    network.add_nodes_from(range(len(graph["nodes"])))
    nodes = np.asarray(graph["nodes"], dtype=float) * .3
    for a, b in graph["edges"]:
        network.add_edge(a, b, weight=float(np.linalg.norm(nodes[a]-nodes[b])))
    return network, nodes


def shortcut_effect(graph, first_edge, second_edge, point_rc):
    original, nodes = weighted_graph(graph)
    changed = original.copy()
    junction = len(nodes)
    point = np.asarray(point_rc) * .3
    first, second = graph["edges"][first_edge], graph["edges"][second_edge]
    distances_to_endpoints = []
    for a, b in (first, second):
        changed.remove_edge(a, b)
        da, db = float(np.linalg.norm(nodes[a]-point)), float(np.linalg.norm(nodes[b]-point))
        assert abs(da+db-original[a][b]["weight"]) < 1e-6
        changed.add_edge(a, junction, weight=da)
        changed.add_edge(junction, b, weight=db)
        distances_to_endpoints.extend([da,db])
    pairs = []
    for a in first:
        for b in second:
            before = nx.shortest_path_length(original,a,b,weight="weight") if nx.has_path(original,a,b) else None
            after = nx.shortest_path_length(changed,a,b,weight="weight")
            if before is not None:
                assert after <= before+1e-6
            pairs.append({"first_endpoint":a,"second_endpoint":b,"before_m":before,"after_m":after,
                          "shortening_m":max(0.,before-after) if before is not None else None,
                          "relative_shortening":max(0.,1-after/before) if before is not None and before>0 else None})
    return {"cross_endpoint_pairs":pairs,
            "nearest_original_endpoint_m":min(distances_to_endpoints),
            "maximum_shortening_m":max((p["shortening_m"] for p in pairs if p["shortening_m"] is not None),default=None),
            "maximum_relative_shortening":max((p["relative_shortening"] for p in pairs if p["relative_shortening"] is not None),default=None)}


def main():
    root = Path("experiments/results/2026-12-07/vector_crossings")
    with (root/"per_crossing.csv").open(newline="",encoding="utf-8") as stream:
        crossings = list(csv.DictReader(stream))
    rows = []
    for crossing in crossings:
        if crossing["intersection_type"] != "Point":
            rows.append({**crossing,"skipped":"Not a single point intersection"})
            continue
        graph = json.loads((Path('data/wildroad_validation/graphs_json')/(crossing['source']+'.json')).read_text())
        point = wkt.loads(crossing['intersection_wkt'])
        rows.append({**crossing,**shortcut_effect(graph,int(crossing['first_edge']),int(crossing['second_edge']),(point.y,point.x))})
    summary = {"scope":"All observed validation crossings; hypothetical node insertion, no model intervention or annotation correction",
               "crossings":rows,"cases_with_positive_shortening":sum(r.get('maximum_shortening_m',0)>1e-6 for r in rows)}
    (root/"shortcut_effects.json").write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()

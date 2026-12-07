"""Fixed-node, nested-edge prototype for additional shortest-path shortening.

This is an empirical loss, not a calibrated guarantee or a complete graph error.
Coordinates use row/column in native WildRoad pixels (0.3 meters per pixel).
"""

import math

import networkx as nx
import numpy as np

from analyze_vector_shortcuts import weighted_graph


def split_crossings(graph, crossings):
    """Keep coincident points on different original edges as different vertices.

    Each crossing contains first_edge, second_edge and point_rc. Candidate links
    join its two edge-specific vertices. No candidate is present in the baseline.
    """
    original, nodes = weighted_graph(graph)
    network = original.copy()
    by_edge = {}
    for index, crossing in enumerate(crossings):
        point = np.asarray(crossing['point_rc'], dtype=float) * .3
        for side, key in enumerate(('first_edge', 'second_edge')):
            edge_index = int(crossing[key])
            a, b = graph['edges'][edge_index]
            vector = nodes[b] - nodes[a]
            squared_length = float(vector @ vector)
            if squared_length <= 0:
                raise ValueError('Cannot split a zero-length original edge')
            fraction = float((point - nodes[a]) @ vector / squared_length)
            projected = nodes[a] + fraction * vector
            if not -1e-9 <= fraction <= 1 + 1e-9 or np.linalg.norm(point-projected) > 1e-6:
                raise ValueError('Crossing point must lie on the original segment')
            by_edge.setdefault(edge_index, []).append((max(0., min(1., fraction)), index, side))
    link_nodes = [[None, None] for _ in crossings]
    next_node = len(nodes)
    for edge_index, positions in sorted(by_edge.items()):
        a, b = graph['edges'][edge_index]
        length = original[a][b]['weight']
        network.remove_edge(a, b)
        previous_fraction, previous_node = 0., a
        for fraction, crossing_index, side in sorted(positions):
            if abs(fraction - previous_fraction) < 1e-10:
                node = previous_node
            elif abs(fraction - 1.) < 1e-10:
                node = b
            else:
                node = next_node
                next_node += 1
            if node != previous_node:
                network.add_edge(previous_node, node, weight=(fraction-previous_fraction)*length)
            link_nodes[crossing_index][side] = node
            previous_fraction, previous_node = fraction, node
        if previous_node != b:
            network.add_edge(previous_node, b, weight=(1-previous_fraction)*length)
    return network, [tuple(pair) for pair in link_nodes]


def shortening_loss(reference, baseline, after):
    """Additional undershoot relative to baseline, for a fixed valid GT pair."""
    if not math.isfinite(reference) or reference <= 0:
        raise ValueError('Reference distance must be finite and positive')
    if math.isnan(baseline) or baseline < 0 or math.isnan(after) or after < 0:
        raise ValueError('Distances must be nonnegative or positive infinity')
    if math.isinf(after):
        return 0.
    return max(0., min(1., (min(baseline, reference)-after)/reference))


def fixed_pair_distances(network, pairs):
    """Missing paths remain infinity; avoid treating them as zero distance."""
    by_start = {}
    for a, _ in pairs:
        if a not in by_start:
            by_start[a] = nx.single_source_dijkstra_path_length(network, a, weight='weight')
    return [by_start[a].get(b, math.inf) for a, b in pairs]

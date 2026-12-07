import unittest

import numpy as np

from run_source_graph_metrics import skeleton_adjacency
from run_apls_controls import graph_json


class SourceGraphTests(unittest.TestCase):
    def test_pixel_graph_preserves_diagonal_and_undirected_adjacency(self):
        mask = np.zeros((6, 6), bool)
        mask[1, 1] = mask[2, 2] = mask[3, 3] = True
        graph = skeleton_adjacency(mask)
        self.assertEqual(len(graph), 3)
        self.assertEqual(sum(map(len, graph.values())) // 2, 2)
        self.assertIn((1, 1), graph[2, 2])

    def test_empty_graph_is_preserved(self):
        self.assertEqual(skeleton_adjacency(np.zeros((5, 5))), {})
        self.assertEqual(graph_json({}), [[], []])

    def test_meters_to_latlon_and_unique_edges(self):
        graph = {(0, 0): [(111111, 0)], (111111, 0): [(0, 0)]}
        nodes, edges = graph_json(graph)
        self.assertEqual(nodes, [[41., -71.], [40., -71.]])
        self.assertEqual(edges, [(0, 1)])

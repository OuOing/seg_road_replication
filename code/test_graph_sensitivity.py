import unittest

import networkx as nx

from graph_sensitivity import critical_bridge, path_similarity, road_graph


class GraphSensitivityTests(unittest.TestCase):
    def test_identity_and_disconnected_paths(self):
        graph = nx.path_graph(4)
        nx.set_edge_attributes(graph, 1.0, "length")
        pairs = [(0, 3), (0, 1)]
        self.assertEqual(path_similarity(graph, graph, pairs)["path_similarity"], 1)
        damaged = graph.copy()
        damaged.remove_edge(1, 2)
        metrics = path_similarity(graph, damaged, pairs)
        self.assertEqual(metrics["path_similarity"], .5)
        self.assertEqual(metrics["disconnected_fraction"], .5)

    def test_middle_bridge_has_most_affected_pairs(self):
        graph = nx.path_graph(4)
        self.assertEqual(set(critical_bridge(graph)), {1, 2})
        self.assertIsNone(critical_bridge(nx.cycle_graph(4)))

    def test_vector_lengths_and_empty_lines(self):
        graph = road_graph(["LINESTRING (0 0, 3 4, 6 8)", "LINESTRING EMPTY"])
        self.assertEqual(graph.number_of_edges(), 2)
        self.assertEqual(nx.shortest_path_length(graph, (0, 0), (6, 8), weight="length"), 10)


if __name__ == "__main__":
    unittest.main()

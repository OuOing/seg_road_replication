import unittest

import numpy as np

from topology_diagnostic import aggregate_topology, mask_topology, skeleton_graph


class TopologyDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.road = np.zeros((80, 80), dtype=bool)
        self.road[40, 16:64] = True

    def test_identity_scores_one(self):
        result = aggregate_topology([mask_topology(self.road, self.road)])
        self.assertEqual(result["cldice"], 1)
        self.assertEqual(result["bidirectional_path_similarity"], 1)

    def test_one_pixel_gap_breaks_long_local_paths(self):
        prediction = self.road.copy()
        prediction[40, 40] = False
        result = aggregate_topology([mask_topology(prediction, self.road)])
        self.assertGreater(result["cldice"], .98)
        self.assertEqual(result["forward_path_similarity"], 0)

    def test_empty_prediction_scores_zero(self):
        result = aggregate_topology([mask_topology(np.zeros_like(self.road), self.road)])
        self.assertEqual(result["cldice"], 0)
        self.assertEqual(result["bidirectional_path_similarity"], 0)

    def test_diagonal_edges_have_euclidean_lengths(self):
        skeleton = np.eye(3, dtype=bool)
        coordinates, graph = skeleton_graph(skeleton)
        self.assertEqual(len(coordinates), 3)
        self.assertAlmostEqual(graph[0, 1], np.sqrt(2))


if __name__ == "__main__":
    unittest.main()

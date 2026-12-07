import unittest

import numpy as np

from wildroad_transfer_pilot import alignment_counts, center_origin, raster_graph, ratios


class WildRoadTransferPilotTests(unittest.TestCase):
    def test_matching_centerline_has_full_coverage_and_support(self):
        line = np.zeros((40, 40), bool)
        line[15, 6:34] = True
        result = ratios(alignment_counts(line, line))
        self.assertEqual(result["centerline_coverage_at_4px"], 1)
        self.assertEqual(result["skeleton_support_at_4px"], 1)

    def test_radius_four_is_inclusive(self):
        target = np.zeros((40, 40), bool)
        prediction = target.copy()
        target[10, 6:34] = True
        prediction[14, 6:34] = True
        self.assertEqual(ratios(alignment_counts(prediction, target))["centerline_coverage_at_4px"], 1)

    def test_row_column_translation_and_crossing_edge(self):
        graph = {"nodes": [[12, 15], [12, 30]], "edges": [[0, 1]]}
        line = raster_graph(graph, 10, 20, 8)
        np.testing.assert_array_equal(np.argwhere(line), [[2, x] for x in range(8)])
        self.assertEqual(graph["nodes"][0], [12, 15])

    def test_empty_denominators_remain_undefined(self):
        result = ratios(alignment_counts(np.zeros((20, 20)), np.zeros((20, 20))))
        self.assertIsNone(result["centerline_coverage_at_4px"])
        self.assertIsNone(result["skeleton_support_at_4px"])

    def test_empty_prediction_cannot_cover_boundary_centerline(self):
        target = np.zeros((20, 20), bool)
        target[5, 5] = True
        self.assertEqual(ratios(alignment_counts(np.zeros_like(target), target))["centerline_coverage_at_4px"], 0)

    def test_fixed_radius_rejects_distant_parallel_prediction(self):
        target = np.zeros((40, 40), bool)
        prediction = target.copy()
        target[10, 6:34] = True
        prediction[16, 6:34] = True
        result = ratios(alignment_counts(prediction, target))
        self.assertEqual(result["centerline_coverage_at_4px"], 0)
        self.assertEqual(result["skeleton_support_at_4px"], 0)

    def test_center_requires_the_declared_context(self):
        self.assertEqual(center_origin(4867, 8192), (1921, 3584))
        with self.assertRaises(ValueError):
            center_origin(1100, 1100)


if __name__ == "__main__":
    unittest.main()

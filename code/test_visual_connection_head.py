import unittest

import numpy as np
import torch

from visual_connection_head import pooled_features


class FrozenFeatureTests(unittest.TestCase):
    def test_pooling_is_symmetric_and_keeps_route_in_last_column(self):
        feature_map = torch.arange(8 * 8, dtype=torch.float32).reshape(1, 1, 8, 8).repeat(1, 128, 1, 1)
        first = {"start_row": 2, "start_column": 1, "end_row": 6, "end_column": 5,
                 "endpoint_score": .9, "line_mean": .7, "distance": 5.6,
                 "minimum_alignment": .8, "minimum_trace_steps": 16,
                 "pcs_line_mean": .6, "route_grid": .55}
        second = {**first, "start_row": 6, "start_column": 5, "end_row": 2, "end_column": 1}
        features = pooled_features(feature_map, [first, second], (8, 8))
        self.assertEqual(features.shape, (2, 391))
        np.testing.assert_allclose(features[0], features[1], atol=1e-5)
        self.assertAlmostEqual(float(features[0, -1]), .55)


if __name__ == "__main__":
    unittest.main()

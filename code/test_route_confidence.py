import unittest

import numpy as np

from route_confidence import route_score


class RouteScoreTests(unittest.TestCase):
    def test_gap_and_bypass(self):
        gap = np.array(
            [[0, 0, 0, 0, 0], [0.95, 0.95, 0.55, 0.95, 0.95]]
        )
        bypass = gap.copy()
        bypass[0, 1:4] = 0.75

        self.assertAlmostEqual(route_score(gap, (1, 0), (1, 4)), 0.55)
        self.assertAlmostEqual(route_score(bypass, (1, 0), (1, 4)), 0.75)

    def test_neighbor_choice_changes_diagonal_path(self):
        probabilities = np.array([[0.9, 0.1], [0.1, 0.8]])
        self.assertAlmostEqual(route_score(probabilities, (0, 0), (1, 1), 4), 0.1)
        self.assertAlmostEqual(route_score(probabilities, (0, 0), (1, 1), 8), 0.8)

    def test_single_pixel_and_invalid_values(self):
        self.assertAlmostEqual(route_score(np.array([[0.6]]), (0, 0), (0, 0)), 0.6)
        with self.assertRaises(ValueError):
            route_score(np.array([[np.nan]]), (0, 0), (0, 0))


if __name__ == "__main__":
    unittest.main()

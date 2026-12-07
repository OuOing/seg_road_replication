import unittest

import numpy as np
from skimage.draw import line

from path_fidelity import local_widest_shortest_path, path_geometry
from route_confidence import route_score


class PathFidelityTests(unittest.TestCase):
    def test_bottleneck_matches_independent_heap_search(self):
        generator = np.random.default_rng(2026)
        for _ in range(12):
            probability = generator.random((6, 7)).astype(np.float32)
            path, score, _ = local_widest_shortest_path(probability, (0, 0), (5, 6))
            self.assertEqual(score, route_score(probability, (0, 0), (5, 6), 8))
            self.assertEqual(tuple(path[0]), (0, 0))
            self.assertEqual(tuple(path[-1]), (5, 6))
            self.assertTrue(np.all(np.abs(np.diff(path, axis=0)) <= 1))

    def test_shortest_tie_break_uses_diagonal_geometry(self):
        path, score, _ = local_widest_shortest_path(np.full((5, 5), .8), (0, 0), (4, 4))
        self.assertEqual(score, .8)
        self.assertAlmostEqual(path_geometry(path, np.ones((5, 5)))["length_pixels"], 4 * np.sqrt(2))

    def test_reachable_detour_does_not_authorize_straight_path(self):
        target = np.zeros((44, 44), dtype=bool)
        target[2:31, 2] = True
        target[30, 2:39] = True
        target[2:31, 38] = True
        probability = np.where(target, .9, .1)
        path, score, _ = local_widest_shortest_path(probability, (2, 2), (2, 38))
        straight = np.array(line(2, 2, 2, 38)).T
        self.assertEqual(score, .9)
        self.assertEqual(path_geometry(path, target)["interior_support_fraction"], 1)
        self.assertLess(path_geometry(straight, target)["interior_support_fraction"], .5)

    def test_empty_annotation_has_zero_support_not_virtual_boundary(self):
        result = path_geometry(np.array([[5, x] for x in range(30)]), np.zeros((40, 40)))
        self.assertEqual(result["full_support_fraction"], 0)
        self.assertEqual(result["interior_support_fraction"], 0)
        self.assertIsNone(result["maximum_distance_to_road"])

    def test_short_path_interior_is_undefined(self):
        self.assertIsNone(path_geometry([[3, 3], [4, 4]], np.ones((10, 10)))["interior_support_fraction"])

    def test_roi_is_bounded_without_changing_global_coordinates(self):
        path, _, box = local_widest_shortest_path(np.full((100, 100), .8), (1, 3), (12, 15), margin=4)
        self.assertEqual(box, (0, 0, 17, 20))
        self.assertTrue(np.all(path[:, 0] < 17))
        with self.assertRaises(ValueError):
            local_widest_shortest_path(np.ones((3, 3)), (-1, 0), (1, 1))

"""Reject executable pickle classes and malformed coordinate graphs."""

import pickle
import unittest

from prepare_wildroad_validation import plain_graph


class PlainGraphAnnotationTests(unittest.TestCase):
    def test_plain_undirected_graph(self):
        graph = plain_graph(pickle.dumps({(0, 1): [(2, 3)], (2, 3): [(0, 1)]}))
        self.assertEqual(graph["nodes"], [(0., 1.), (2., 3.)])
        self.assertEqual(graph["edges"], [(0, 1)])

    def test_global_class_loading_is_rejected(self):
        with self.assertRaises(pickle.UnpicklingError):
            plain_graph(pickle.dumps(complex(1, 2)))

    def test_missing_neighbor_is_rejected(self):
        with self.assertRaises(ValueError):
            plain_graph(pickle.dumps({(0, 1): [(2, 3)]}))

    def test_nonfinite_coordinate_is_rejected(self):
        with self.assertRaises(ValueError):
            plain_graph(pickle.dumps({(float("nan"), 1): []}))

    def test_self_loop_is_rejected(self):
        with self.assertRaises(ValueError):
            plain_graph(pickle.dumps({(0, 1): [(0, 1)]}))

    def test_asymmetric_adjacency_is_rejected(self):
        with self.assertRaises(ValueError):
            plain_graph(pickle.dumps({(0, 1): [(2, 3)], (2, 3): []}))


if __name__ == "__main__":
    unittest.main()

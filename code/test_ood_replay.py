"""Independent boundary examples for frozen score and structure replay."""
import unittest
import numpy as np
from sklearn.metrics import average_precision_score
from audit_ood_holdout import WeightedAP, components, measures


class ReplayBoundaries(unittest.TestCase):
    def test_weighted_ties_and_absent_sources(self):
        y = np.asarray([1, 0, 1, 0, 1, 0])
        p = np.asarray([.8, .8, .4, .4, .2, .1])
        for w in (np.asarray([2, 1, 3, 0, 1, 0]), np.asarray([0, 0, 2, 1, 1, 3])):
            actual = WeightedAP(y, p)(w)
            expanded = np.repeat(np.arange(len(y)), w)
            self.assertAlmostEqual(actual, average_precision_score(y[expanded], p[expanded]), places=14)

    def test_single_class_is_undefined(self):
        y, p = np.asarray([0, 1]), np.asarray([.3, .7])
        self.assertIsNone(WeightedAP(y, p)(np.asarray([0, 3])))
        self.assertIsNone(WeightedAP(y, p)(np.asarray([3, 0])))
        self.assertIsNone(measures([1, 1], [.2, .5])['ap'])

    def test_components_keep_isolates_and_cycles(self):
        self.assertEqual(components(5, [(0, 1), (1, 2), (2, 0)]), 3)
        self.assertEqual(components(5, []), 5)

    def test_ece_includes_probability_one(self):
        value = measures([0, 1], [1., 1.])
        self.assertEqual(value['ece10'], .5)
        self.assertEqual(value['brier'], .5)


if __name__ == '__main__':
    unittest.main()

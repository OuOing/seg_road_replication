import unittest
import numpy as np
from single_bridge_effects import cross_bridge_effect


class SingleBridgeTest(unittest.TestCase):
    def test_shortcut_and_wrong_component_are_separate(self):
        r=cross_bridge_effect([[10.,np.inf]],[[2.,5.]])
        self.assertEqual(r['new_false_reachable_pairs'],1);self.assertEqual(r['recovered_positive_pairs'],1)
        self.assertAlmostEqual(r['maximum_shortening_loss'],.8)

    def test_no_controls_is_unobservable(self):
        self.assertFalse(cross_bridge_effect(np.empty((0,3)),np.empty((0,3)))['observable'])

    def test_recovered_long_detour_does_not_get_negative_utility(self):
        r=cross_bridge_effect([[10.]],[[30.]])
        self.assertEqual(r['maximum_shortening_loss'],0.);self.assertEqual(r['positive_pair_error_reduction_sum'],0.)


if __name__=='__main__':unittest.main()

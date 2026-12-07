import unittest

import numpy as np

from graph_corridor import GraphCorridorReference
from tolerance_candidates import features_and_labels,tolerance_state


class ToleranceLabelTests(unittest.TestCase):
    def test_three_states_and_reject_nonnested_inputs(self):
        self.assertEqual([tolerance_state(0,0),tolerance_state(0,1),tolerance_state(1,1)],[0,1,2])
        with self.assertRaises(ValueError):
            tolerance_state(1,0)

    def test_offset_corridor_is_tolerance_sensitive_without_gt_feature_leakage(self):
        graph={'nodes':[[10,0],[10,100]],'edges':[[0,1]]}
        reference=GraphCorridorReference(graph,scale=1.)
        path=np.array([[15,c] for c in range(20,81)])
        probability=np.full((120,120),.8,dtype=np.float32)
        result=features_and_labels(probability,path,[1,1],reference)
        self.assertEqual(result['state'],1)
        self.assertEqual((result['lower_label'],result['upper_label']),(0,1))
        changed=features_and_labels(probability,path,[1,1],GraphCorridorReference({'nodes':[[15,0],[15,100]],'edges':[[0,1]]},scale=1.))
        for key in ('endpoint_min','endpoint_distance_m','straight_mean','local_bottleneck','route_mean','route_length_ratio'):
            self.assertEqual(result[key],changed[key])
        self.assertEqual(changed['state'],2)

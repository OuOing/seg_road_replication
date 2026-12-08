import unittest
import numpy as np

from train_target_alignment_pilot import proposal_metrics


class TargetAlignmentMetricTests(unittest.TestCase):
    def test_selection_uses_unique_undirected_proposals_and_maximum_direction(self):
        pairs=np.array([[[0,1],[1,0],[0,0]]]);valid=np.array([[True,True,False]])
        y,p=proposal_metrics(pairs,valid,np.array([[1,1,0]]),np.array([[.2,.8,.99]]))
        np.testing.assert_array_equal(y,[1]);np.testing.assert_allclose(p,[.8])

    def test_conflicting_path_labels_cannot_be_silently_merged(self):
        with self.assertRaises(AssertionError):
            proposal_metrics(np.array([[[0,1],[1,0]]]),np.array([[True,True]]),np.array([[0,1]]),np.array([[.2,.8]]))


if __name__=='__main__':unittest.main()

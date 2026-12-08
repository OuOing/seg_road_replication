import unittest
import numpy as np

from graph_corridor import GraphCorridorReference
from target_alignment_data import path_targets


class TargetAlignmentDataTests(unittest.TestCase):
    def test_same_path_directions_share_target_with_anisotropic_scale(self):
        reference=GraphCorridorReference({'nodes':[[46,12],[46,22]],'edges':[[0,1]]},scale=1)
        points=np.array([[2,3],[12,3]],dtype=np.float32)
        pairs=np.array([[[0,1],[1,0],[0,0]]]);valid=np.array([[True,True,False]])
        labels,count=path_targets(points,pairs,valid,[20,10],[2,1],reference,True)
        np.testing.assert_array_equal(labels,[[1,1,0]])
        self.assertEqual(count['unique_paths'],1);self.assertEqual(count['nested_checks'],1)

    def test_unsupported_path_is_negative_without_dropping_the_query(self):
        reference=GraphCorridorReference({'nodes':[[100,100],[100,120]],'edges':[[0,1]]},scale=1)
        labels,count=path_targets(np.array([[0,0],[20,0]]),np.array([[[0,1]]]),np.array([[True]]),[0,0],[1,1],reference)
        self.assertEqual(float(labels[0,0]),0);self.assertEqual(count['unique_paths'],1)


if __name__=='__main__':unittest.main()

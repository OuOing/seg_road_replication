import unittest

import numpy as np

from analyze_samroad_native_confidence import metric,native_queries
from graph_corridor import GraphCorridorReference


class NativeConfidenceTests(unittest.TestCase):
    def cache(self):
        return {'points_rc':np.array([[5,2],[5,12],[10,12]]),'query_edges':np.array([[0,1],[1,0],[1,2]]),
                'edge_scores':np.array([.4,.8,.2]),'accepted_undirected_edges':np.array([[0,1]]),
                'probability':np.full((20,20,2),.4,dtype=np.float32)}

    def test_direction_reduction_anisotropic_units_and_reference_alignment(self):
        values=list(native_queries(self.cache(),np.array([2.,1.])))
        self.assertEqual(len(values),2)
        row,path=values[0]
        self.assertEqual(row['directions'],2);self.assertEqual(row['score_max'],.8)
        self.assertAlmostEqual(row['score_mean'],.6);self.assertAlmostEqual(row['length_m'],10.)
        self.assertLessEqual(np.linalg.norm(np.diff(path,axis=0),axis=1).max(),1.)
        np.testing.assert_allclose(path[[0,-1]],[[10,2],[10,12]])
        reference=GraphCorridorReference({'nodes':[[10,2],[10,12]],'edges':[[0,1]]},scale=1)
        self.assertTrue(reference.evaluate(path,4)['graph_supported_proxy'])

    def test_published_acceptance_set_mismatch_is_rejected(self):
        cache=self.cache();cache['accepted_undirected_edges']=np.empty((0,2),dtype=int)
        with self.assertRaises(AssertionError):list(native_queries(cache,np.ones(2)))

    def test_boundary_queries_do_not_interpolate_uncovered_nan_pixels(self):
        probability=np.full((4,4,2),np.nan,dtype=np.float32);probability[1:3,1:3]=.4
        covered=np.zeros((4,4),dtype=bool);covered[1:3,1:3]=True
        cache={'points_rc':np.array([[1,1],[2,2]]),'query_edges':np.array([[0,1]]),'edge_scores':np.array([.7]),
               'accepted_undirected_edges':np.array([[0,1]]),'probability':probability,'covered':covered}
        row,_=next(native_queries(cache,np.ones(2)))
        self.assertAlmostEqual(row['straight_mean'],.4,places=6)

    def test_metric_denominators_and_hand_calculated_brier(self):
        value=metric([1,0],[.75,.25])
        self.assertAlmostEqual(value['brier'],.0625);self.assertAlmostEqual(value['ece10'],.25)
        self.assertEqual(value['ap'],1.)
        self.assertIsNone(metric([0,0],[.2,.3])['ap'])
        self.assertIsNone(metric([],[])['brier'])


if __name__=='__main__':unittest.main()

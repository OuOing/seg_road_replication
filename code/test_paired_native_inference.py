import unittest

import numpy as np

from paired_native_inference import aggregate_contexts


class PairedContextsTest(unittest.TestCase):
    def test_overlapping_contexts_keep_directed_scores(self):
        nodes=np.asarray([[70,70],[72,74]],dtype=np.int64)
        local=nodes[:,::-1]-64
        pairs=np.asarray([[[0,1]],[[1,0]]]);valid=np.ones((2,1),dtype=bool)
        old=np.asarray([[.2],[.6]],dtype=np.float32);new=np.asarray([[.4],[.8]],dtype=np.float32)
        contexts=[(local,pairs,valid,old,new)]*256
        keys,base,alternate=aggregate_contexts(nodes,(640,640),contexts)
        np.testing.assert_array_equal(keys,[[0,1],[1,0]])
        np.testing.assert_allclose(base,[.2,.6],atol=2e-6)
        np.testing.assert_allclose(alternate,[.4,.8],atol=2e-6)

    def test_empty_graph_is_not_a_positive_score(self):
        keys,base,alternate=aggregate_contexts(np.empty((0,2),dtype=int),(640,640),[])
        self.assertEqual(keys.shape,(0,2));self.assertEqual(len(base),0);self.assertEqual(len(alternate),0)

    def test_context_coordinate_mismatch_stops_replay(self):
        nodes=np.asarray([[70,70]],dtype=int)
        context=(np.asarray([[7,6]]),np.zeros((1,1,2),dtype=int),np.zeros((1,1),dtype=bool),np.zeros((1,1)),np.zeros((1,1)))
        with self.assertRaises(AssertionError):aggregate_contexts(nodes,(640,640),[context]*256)


if __name__=='__main__':unittest.main()

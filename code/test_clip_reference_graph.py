import unittest
from clip_reference_graph import clip_reference_graph


class ReferenceClipTests(unittest.TestCase):
    def test_crossing_edges_keep_separate_boundary_identities(self):
        graph={'nodes':[[-2,-2],[2,2],[-2,2],[2,-2]],'edges':[[0,1],[2,3]]}
        clipped=clip_reference_graph(graph,(0,-1,1,1))
        self.assertEqual(len(clipped['nodes']),4)
        self.assertEqual(clipped['nodes'].count([0.,0.]),2)
        self.assertFalse(set(clipped['edges'][0])&set(clipped['edges'][1]))

    def test_shared_original_boundary_node_stays_shared(self):
        graph={'nodes':[[0,0],[1,1],[1,-1]],'edges':[[0,1],[0,2]]}
        clipped=clip_reference_graph(graph,(0,-2,2,2))
        self.assertEqual(len(clipped['nodes']),3)
        self.assertEqual(len(set(clipped['edges'][0])&set(clipped['edges'][1])),1)

    def test_outside_endpoints_crossing_window_are_retained(self):
        graph={'nodes':[[1,-2],[1,3]],'edges':[[0,1]]}
        clipped=clip_reference_graph(graph,(0,0,2,2))
        self.assertEqual(clipped['nodes'],[[1.,0.],[1.,2.]])
        self.assertTrue(all(i[0]=='edge' for i in clipped['identities']))

    def test_tangent_point_has_no_road_length(self):
        clipped=clip_reference_graph({'nodes':[[-1,-1],[0,0]],'edges':[[0,1]]},(0,0,1,1))
        self.assertEqual(clipped['edges'],[])


if __name__=='__main__':unittest.main()

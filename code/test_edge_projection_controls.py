import unittest

import numpy as np
from scipy.sparse.csgraph import connected_components,dijkstra

from bridge_only_pilot import weighted_graph
from edge_projection_controls import node_first_edge_fallback,split_edges


class EdgeProjectionTest(unittest.TestCase):
    def test_crossing_projections_keep_different_edge_identity(self):
        points=np.asarray([[0.,-10.],[0.,10.],[-10.,0.],[10.,0.]])
        new,edges,mapping=split_edges(points,[(0,1),(2,3)],[(0,.5),(1,.5)])
        a,b=mapping[(0,.5)],mapping[(1,.5)];self.assertNotEqual(a,b)
        np.testing.assert_array_equal(new[a],new[b]);graph=weighted_graph(new,edges)
        self.assertEqual(connected_components(graph,directed=False)[0],2)
        self.assertTrue(np.isinf(dijkstra(graph,directed=False,indices=[a])[0,b]))

    def test_old_node_mapping_is_frozen_before_new_edge_control(self):
        points=np.asarray([[0.,0.],[0.,10.]])
        new,edges,targets,matched,offset,meta=node_first_edge_fallback(points,[(0,1)],[[0.,1.],[0.,5.],[8.,5.]])
        np.testing.assert_array_equal(targets,[0,1]);self.assertEqual(matched[0],0);self.assertEqual(offset[0],1.)
        self.assertEqual(meta['old_control_count'],1);self.assertEqual(meta['new_projected_controls'],1)
        graph=weighted_graph(new,edges);self.assertAlmostEqual(float(graph.sum()/2),10.)
        self.assertAlmostEqual(dijkstra(graph,directed=False,indices=[0])[0,1],10.)

    def test_exact_endpoint_does_not_create_duplicate_node(self):
        points=np.asarray([[0.,0.],[0.,10.]])
        new,edges,mapping=split_edges(points,[(0,1)],[(0,0.),(0,1.),(0,.5),(0,.5)])
        self.assertEqual(len(new),3);self.assertEqual(mapping[(0,0.)],0);self.assertEqual(mapping[(0,1.)],1)
        self.assertEqual(len(edges),2)


if __name__=='__main__':unittest.main()

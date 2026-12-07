import unittest

from vector_crossing_audit import crossing_pairs


class VectorCrossingTests(unittest.TestCase):
    def test_disconnected_cross_is_not_inserted_into_vector_graph(self):
        graph={"nodes":[[10,20],[30,20],[20,10],[20,30]],"edges":[[0,1],[2,3]]}
        rows=crossing_pairs(graph)
        self.assertEqual(len(rows),1)
        self.assertFalse(rows[0]["same_vector_component"])
        self.assertTrue(rows[0]["two_line_raster_merged"])
        self.assertEqual(len(graph['nodes']),4)

    def test_shared_junction_is_not_an_unnoded_crossing(self):
        graph={"nodes":[[10,20],[20,20],[30,20],[20,30]],"edges":[[0,1],[1,2],[1,3]]}
        self.assertEqual(crossing_pairs(graph),[])

    def test_nonintersecting_parallel_edges_are_not_flagged(self):
        graph={"nodes":[[0,0],[10,0],[0,5],[10,5]],"edges":[[0,1],[2,3]]}
        self.assertEqual(crossing_pairs(graph),[])

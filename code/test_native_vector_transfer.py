import unittest

from run_native_vector_transfer import model_grid_shape,native_graph


class NativeVectorTests(unittest.TestCase):
    def test_grid_matches_physical_gsd_with_rounding(self):
        h,w=model_grid_shape(4867,8192)
        self.assertLess(abs(4867*.3/h-500/512),.001)
        self.assertLess(abs(8192*.3/w-500/512),.001)

    def test_graph_scaling_does_not_join_crossings(self):
        raw={"nodes":[[0,1],[2,1],[1,0],[1,2]],"edges":[[0,1],[2,3]]}
        graph=native_graph(raw)
        self.assertEqual(len(graph),4)
        self.assertEqual(sum(map(len,graph.values())),4)
        self.assertNotIn((.3,.3),graph)
        self.assertEqual(raw["nodes"][0],[0,1])

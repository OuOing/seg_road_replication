import unittest

from analyze_vector_shortcuts import shortcut_effect


class VectorShortcutTests(unittest.TestCase):
    def test_preserves_reachability_but_shortens_a_detour(self):
        graph={"nodes":[[0,5],[10,5],[5,0],[5,10],[20,5],[20,20],[5,20]],
               "edges":[[0,1],[2,3],[1,4],[4,5],[5,6],[6,3]]}
        result=shortcut_effect(graph,0,1,(5,5))
        self.assertGreater(result['maximum_shortening_m'],0)
        self.assertTrue(all(p['before_m'] is not None for p in result['cross_endpoint_pairs']))
        self.assertEqual(len(graph['nodes']),7)

    def test_disconnected_input_records_new_reachability(self):
        graph={"nodes":[[0,5],[10,5],[5,0],[5,10]],"edges":[[0,1],[2,3]]}
        result=shortcut_effect(graph,0,1,(5,5))
        self.assertTrue(all(p['before_m'] is None for p in result['cross_endpoint_pairs']))
        self.assertIsNone(result['maximum_relative_shortening'])

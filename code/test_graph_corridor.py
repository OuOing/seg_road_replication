import unittest

import numpy as np

from graph_corridor import GraphCorridorReference


class GraphCorridorTests(unittest.TestCase):
    def test_geometric_crossing_keeps_illegal_turn_disconnected_within_corridor(self):
        graph={'nodes':[[0,50],[100,50],[50,0],[50,100],[200,50],[200,200],[50,200]],
               'edges':[[0,1],[2,3],[1,4],[4,5],[5,6],[6,3]]}
        ref=GraphCorridorReference(graph,scale=1.)
        path=[[0,50],[50,50],[50,0]]
        result=ref.evaluate(path,radius=2.)
        self.assertTrue(result['global_reachable'])
        self.assertEqual(result['geometry_support_fraction'],1.)
        self.assertFalse(result['corridor_feasible'])
        self.assertEqual(result,ref.evaluate(path[::-1],radius=2.))

    def test_shared_original_node_allows_real_turn(self):
        graph={'nodes':[[0,50],[50,50],[50,0]],'edges':[[0,1],[1,2]]}
        result=GraphCorridorReference(graph,scale=1.).evaluate([[0,50],[50,50],[50,0]],radius=2.)
        self.assertTrue(result['graph_supported_proxy'])
        self.assertAlmostEqual(result['corridor_distance_m'],100.)

    def test_endpoints_inside_a_long_original_edge_are_clipped_and_attached(self):
        graph={'nodes':[[0,0],[0,1000]],'edges':[[0,1]]}
        result=GraphCorridorReference(graph,scale=1.).evaluate([[0,200],[0,400]],radius=1.)
        self.assertTrue(result['graph_supported_proxy'])
        self.assertAlmostEqual(result['corridor_distance_m'],200.)

    def test_clipped_intervals_cannot_jump_across_outside_segment(self):
        graph={'nodes':[[0,0],[0,100]],'edges':[[0,1]]}
        result=GraphCorridorReference(graph,scale=1.).evaluate([[0,0],[50,0],[50,100],[0,100]],radius=2.)
        self.assertTrue(result['global_reachable'])
        self.assertFalse(result['corridor_feasible'])

    def test_support_gate_rejects_long_excursion_even_when_local_alternate_exists(self):
        graph={'nodes':[[0,0],[0,100]],'edges':[[0,1]]}
        path=[[0,0],[30,0],[30,50],[30,100],[0,100]]
        result=GraphCorridorReference(graph,scale=1.).evaluate(path,radius=1.)
        self.assertFalse(result['graph_supported_proxy'])

    def test_empty_reference_and_physical_coordinate_scaling(self):
        empty=GraphCorridorReference({'nodes':[],'edges':[]})
        self.assertFalse(empty.evaluate([[0,0],[0,100]])['corridor_feasible'])
        ref=GraphCorridorReference({'nodes':[[10,100],[10,200]],'edges':[[0,1]]})
        result=ref.evaluate([[3,33],[3,57]],radius=.2)
        self.assertTrue(result['graph_supported_proxy'])
        self.assertAlmostEqual(result['corridor_distance_m'],24.)

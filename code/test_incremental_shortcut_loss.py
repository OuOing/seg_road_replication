import math
import unittest

import networkx as nx

from analyze_vector_shortcuts import weighted_graph
from incremental_shortcut_loss import fixed_pair_distances, shortening_loss, split_crossings


class IncrementalShortcutTests(unittest.TestCase):
    def test_coincident_points_keep_original_components_until_linked(self):
        graph = {'nodes': [[0,5],[10,5],[5,0],[5,10]], 'edges': [[0,1],[2,3]]}
        split, links = split_crossings(graph, [{'first_edge':0,'second_edge':1,'point_rc':[5,5]}])
        self.assertEqual(nx.number_connected_components(split), 2)
        self.assertNotEqual(*links[0])
        split.add_edge(*links[0], weight=0.)
        self.assertEqual(nx.number_connected_components(split), 1)
        self.assertAlmostEqual(nx.shortest_path_length(split,0,2,weight='weight'), 3.)

    def test_multiple_splits_on_one_edge_preserve_distances(self):
        graph = {'nodes': [[0,0],[0,10],[-5,2],[5,2],[-5,8],[5,8]],
                 'edges': [[0,1],[2,3],[4,5]]}
        crossings = [{'first_edge':0,'second_edge':1,'point_rc':[0,2]},
                     {'first_edge':0,'second_edge':2,'point_rc':[0,8]}]
        original, _ = weighted_graph(graph)
        split, links = split_crossings(graph, crossings)
        pairs = [(0,1),(2,3),(4,5),(0,2)]
        self.assertEqual(fixed_pair_distances(original,pairs), fixed_pair_distances(split,pairs))
        self.assertNotEqual(links[0][0], links[1][0])
        self.assertAlmostEqual(split.size(weight='weight'), original.size(weight='weight'))

    def test_already_wrong_baseline_only_charged_additional_damage(self):
        self.assertEqual(shortening_loss(100., 40., 40.), 0.)
        self.assertAlmostEqual(shortening_loss(100., 40., 20.), .2)
        self.assertEqual(shortening_loss(100., math.inf, math.inf), 0.)
        self.assertAlmostEqual(shortening_loss(100., math.inf, 40.), .6)

    def test_nested_edges_yield_monotone_loss_with_fixed_pairs(self):
        network = nx.Graph()
        network.add_weighted_edges_from([(0,1,50.),(1,2,50.),(2,3,50.)])
        pairs = [(0,2),(0,3)]
        baseline = fixed_pair_distances(network,pairs)
        previous = [0., 0.]
        for edge in [(0,2,40.),(0,3,10.)]:
            network.add_edge(edge[0],edge[1],weight=edge[2])
            after = fixed_pair_distances(network,pairs)
            losses = [shortening_loss(r,r,a) for r,a in zip(baseline,after)]
            self.assertTrue(all(new >= old for new,old in zip(losses,previous)))
            previous = losses

    def test_invalid_reference_and_nonsegment_split_fail(self):
        for reference in (0., -1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                shortening_loss(reference, 1., 1.)
        graph = {'nodes': [[0,0],[0,10],[2,0],[2,10]], 'edges': [[0,1],[2,3]]}
        with self.assertRaises(ValueError):
            split_crossings(graph,[{'first_edge':0,'second_edge':1,'point_rc':[0,5]}])

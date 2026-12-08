import itertools
import unittest

import networkx as nx
import numpy as np

from component_damage_audit import ConnectivityDamageCounter


class ComponentDamageTests(unittest.TestCase):
    def test_repeated_edges_and_unlabelled_path_vertices(self):
        counter=ConnectivityDamageCounter(3,[0,2],[0,1],[10,20])
        self.assertEqual(counter.link(0,1),(0,None))
        added,witness=counter.link(1,2)
        self.assertEqual(added,1);self.assertEqual(set(witness),{10,20})
        self.assertEqual(counter.link(0,2),(0,None))

    def test_existing_wrong_baseline_pair_is_not_charged_again(self):
        counter=ConnectivityDamageCounter(2,[0,0,1],[0,1,0],[10,20,30])
        self.assertEqual(counter.link(0,1)[0],1)

    def test_population_multiplicity_is_preserved(self):
        counter=ConnectivityDamageCounter(2,[0,0,0,1,1],[0,0,0,1,1],list(range(5)))
        self.assertEqual(counter.link(0,1)[0],6)

    def test_random_prefix_counts_match_independent_exhaustive_pairs(self):
        rng=np.random.default_rng(20261208)
        for _ in range(30):
            population=rng.integers(0,8,size=12)
            reference=rng.integers(0,3,size=12)
            counter=ConnectivityDamageCounter(8,population,reference,list(range(12)))
            graph=nx.Graph();graph.add_nodes_from(range(8))
            for _ in range(15):
                a,b=rng.integers(0,8,size=2)
                graph.add_edge(int(a),int(b));counter.link(a,b)
                brute=sum(population[i]!=population[j] and reference[i]!=reference[j] and nx.has_path(graph,int(population[i]),int(population[j]))
                          for i,j in itertools.combinations(range(12),2))
                self.assertEqual(counter.new_pairs,brute)

    def test_empty_matched_population_has_zero_count(self):
        counter=ConnectivityDamageCounter(2,[],[],[])
        self.assertEqual(counter.link(0,1),(0,None))

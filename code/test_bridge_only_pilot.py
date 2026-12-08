import unittest

import numpy as np

from bridge_only_pilot import forest_selection,weighted_graph


class BridgeForestTest(unittest.TestCase):
    def test_dynamic_cycle_rejection_and_strict_threshold(self):
        rows=[{'first':0,'last':1,'score':.8},{'first':1,'last':2,'score':.7},{'first':0,'last':2,'score':.6},{'first':2,'last':3,'score':.5}]
        selected=forest_selection(rows,np.arange(4),'score',10,.5)
        self.assertEqual([(r['first'],r['last']) for r in selected],[(0,1),(1,2)])

    def test_initial_components_and_zero_budget(self):
        rows=[{'first':0,'last':1,'score':.9},{'first':1,'last':2,'score':.8}]
        self.assertEqual(forest_selection(rows,[0,0,1],'score',0),[])
        self.assertEqual(forest_selection(rows,[0,0,1],'score',1),[rows[1]])

    def test_undirected_duplicates_do_not_double_edge_length(self):
        matrix=weighted_graph(np.asarray([[0.,0.],[0.,3.]]),[(0,1),(1,0),(0,1)])
        self.assertEqual(matrix[0,1],3.);self.assertEqual(matrix[1,0],3.)


if __name__=='__main__':unittest.main()

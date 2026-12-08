import unittest

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix

from functional_graph_diagnostics import selected_distances,endpoint_attached_distances


class ChunkedDistanceTests(unittest.TestCase):
    def test_distances_match_networkx_with_duplicates_and_disconnected_nodes(self):
        edges=[(0,1,2.),(1,2,3.),(0,2,9.),(3,4,0.)]
        graph=nx.Graph();graph.add_nodes_from(range(6));graph.add_weighted_edges_from(edges)
        row=[];column=[];weights=[]
        for a,b,w in edges:row.extend([a,b]);column.extend([b,a]);weights.extend([w,w])
        sparse=csr_matrix((weights,(row,column)),shape=(6,6))
        controls=[2,0,2,3,5,4]
        expected=np.array([[nx.shortest_path_length(graph,a,b,weight='weight') if nx.has_path(graph,a,b) else np.inf
                            for b in controls] for a in controls])
        for chunk in (1,2,4,20):np.testing.assert_allclose(selected_distances(sparse,controls,chunk),expected)

    def test_empty_and_invalid_chunk(self):
        self.assertEqual(selected_distances(csr_matrix((3,3)),[]).shape,(0,0))
        with self.assertRaises(ValueError):selected_distances(csr_matrix((3,3)),[0],0)

    def test_endpoint_offsets_match_explicit_leaf_graph_before_and_after_repair(self):
        graph=nx.Graph();graph.add_nodes_from(range(4));graph.add_weighted_edges_from([(0,1,2.),(1,2,3.)])
        controls=[0,2,0,3];offsets=[.3,0.,1.,.5]
        for repair in (False,True):
            if repair:graph.add_edge(2,3,weight=4.)
            base=np.array([[nx.shortest_path_length(graph,a,b,weight='weight') if nx.has_path(graph,a,b) else np.inf
                            for b in controls] for a in controls])
            attached=graph.copy()
            for i,(vertex,offset) in enumerate(zip(controls,offsets)):attached.add_edge(('leaf',i),vertex,weight=offset)
            expected=np.array([[nx.shortest_path_length(attached,('leaf',a),('leaf',b),weight='weight')
                                if nx.has_path(attached,('leaf',a),('leaf',b)) else np.inf for b in range(4)] for a in range(4)])
            np.testing.assert_allclose(endpoint_attached_distances(base,offsets),expected)
        with self.assertRaises(ValueError):endpoint_attached_distances(np.zeros((1,1)),[-1])


if __name__=='__main__':unittest.main()

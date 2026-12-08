from pathlib import Path
import unittest

import numpy as np

from samroad_domain_data import author_graph_helpers
from graph_corridor import GraphCorridorReference
from audit_samroad_sampling_density import length_bounded_targets


@unittest.skipUnless(Path('.venv/samroad-tools/igraph').exists() and Path('runs/vendor/sam_road/graph_utils.py').exists(),
                     'Isolated graph-sampling dependencies and pinned source not installed')
class SamroadGraphLabelTests(unittest.TestCase):
    def test_crossing_original_edges_remain_disconnected_after_subdivision(self):
        helper=author_graph_helpers('runs/vendor/sam_road')
        graph={'nodes':[[-8,0],[8,0],[0,-8],[0,8]],'edges':[[0,1],[2,3]]}
        original=helper.igraph_from_adj_dict(graph,lambda x:np.asarray(x))
        split=helper.subdivide_graph(original,4)
        self.assertEqual(len(split.connected_components()),2)
        self.assertEqual(sum(np.array_equal(p,[0,0]) for p in split.vs['point']),2)

    def test_bfs_stops_at_first_target_instead_of_labeling_global_reachability(self):
        helper=author_graph_helpers('runs/vendor/sam_road')
        graph=helper.igraph_from_adj_dict({'nodes':[[0,0],[1,0],[2,0]],'edges':[[0,1],[1,2]]},lambda x:x)
        reached=helper.bfs_with_conditions(graph,0,{1,2},16)
        self.assertIn(1,reached);self.assertNotIn(2,reached)

    def test_direct_query_negative_can_have_a_supported_specific_path(self):
        helper=author_graph_helpers('runs/vendor/sam_road')
        native={'nodes':[[0,0],[0,16],[0,32]],'edges':[[0,1],[1,2]]}
        graph=helper.igraph_from_adj_dict(native,lambda x:x)
        self.assertNotIn(2,helper.bfs_with_conditions(graph,0,{1,2},16))
        path=np.column_stack([np.zeros(33),np.arange(33)])
        self.assertTrue(GraphCorridorReference(native,scale=1).evaluate(path,4)['graph_supported_proxy'])

    def test_hop_labels_can_change_after_geometric_refinement_but_length_labels_do_not(self):
        helper=author_graph_helpers('runs/vendor/sam_road')
        raw=helper.igraph_from_adj_dict({'nodes':[[0,0],[0,48]],'edges':[[0,1]]},lambda x:x)
        base=helper.subdivide_graph(raw,4);refined=helper.subdivide_graph(base,2)
        self.assertIn(1,helper.bfs_with_conditions(base,0,{1},16))
        self.assertNotIn(1,helper.bfs_with_conditions(refined,0,{1},16))
        self.assertIn(1,length_bounded_targets(base,0,{1},64))
        self.assertIn(1,length_bounded_targets(refined,0,{1},64))


if __name__=='__main__':unittest.main()

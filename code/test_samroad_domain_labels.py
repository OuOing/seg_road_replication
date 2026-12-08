from pathlib import Path
import unittest

import numpy as np

from samroad_domain_data import author_graph_helpers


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


if __name__=='__main__':unittest.main()

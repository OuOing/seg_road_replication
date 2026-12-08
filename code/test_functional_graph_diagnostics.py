import unittest

import numpy as np

from functional_graph_diagnostics import distances,functional_losses,pixel_edge_universe


class FunctionalGraphTests(unittest.TestCase):
    def test_candidate_vertices_start_isolated_and_duplicate_paths_do_not_change_weights(self):
        mask=np.array([[1,1,0,1,1]],dtype=bool)
        path=np.array([[0,1],[0,2],[0,3]])
        universe=pixel_edge_universe(mask,[path,path],[1,1])
        controls=[int(universe['mapping'][0]),int(universe['mapping'][4])]
        self.assertTrue(np.isinf(distances(universe,[],controls)[0,1]))
        self.assertEqual(distances(universe,[0],controls)[0,1],4.)
        self.assertEqual(distances(universe,[0,1],controls)[0,1],4.)

    def test_incremental_shortening_does_not_charge_existing_error(self):
        ref=np.array([[0,100],[100,0.]])
        base=np.array([[0,40],[40,0.]])
        self.assertEqual(functional_losses(ref,base,base)['maximum_loss'],0.)
        after=np.array([[0,20],[20,0.]])
        self.assertAlmostEqual(functional_losses(ref,base,after)['maximum_loss'],.2)

    def test_new_cross_component_reachability_charged_only_if_new(self):
        ref=np.array([[0,np.inf],[np.inf,0]])
        after=np.array([[0,2],[2,0.]])
        self.assertEqual(functional_losses(ref,ref,after)['maximum_loss'],1.)
        self.assertEqual(functional_losses(ref,after,after)['maximum_loss'],0.)

    def test_additional_control_can_expose_previously_unmeasured_damage(self):
        ref=np.array([[0,10,100],[10,0,90],[100,90,0.]])
        after=np.array([[0,10,20],[10,0,10],[20,10,0.]])
        old=functional_losses(ref[:2,:2],ref[:2,:2],after[:2,:2])
        expanded=functional_losses(ref,ref,after)
        self.assertEqual(old['maximum_loss'],0.)
        self.assertGreater(expanded['maximum_loss'],.8)

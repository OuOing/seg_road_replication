import unittest

import numpy as np

from prepare_wildroad_training import patch_origins,raster_band,scaled_shape,source_roles


class WildRoadPreparationTests(unittest.TestCase):
    def test_roles_are_exhaustive_disjoint_order_independent(self):
        sources = [f'data{i}' for i in range(100)]
        roles = source_roles(sources)
        self.assertEqual(roles,source_roles(sources[::-1]))
        self.assertEqual([len(v) for v in roles.values()],[65,10,15,10])
        self.assertEqual(len(set(s for group in roles.values() for s in group)),100)

    def test_raster_keeps_row_column_order_and_clips_outside(self):
        graph = {'nodes':[[20,-10],[20,60]],'edges':[[0,1]]}
        mask = np.asarray(raster_band(graph,(100,200),(100,200)))
        self.assertTrue(mask[20,10]>0)
        self.assertEqual(mask[10,20],0)
        self.assertEqual(np.count_nonzero(mask[:,10]),3)

    def test_patches_reproducible_in_bounds_without_using_selection_labels(self):
        graph = {'nodes':[[0,0],[8191,8191]],'edges':[[0,1]]}
        shape = scaled_shape(8192,8192)
        first = patch_origins('source','backbone_fit',graph,(8192,8192),shape)
        self.assertEqual(first,patch_origins('source','backbone_fit',graph,(8192,8192),shape))
        self.assertEqual(len(first),8)
        self.assertTrue(all(0<=r<=shape[0]-512 and 0<=c<=shape[1]-512 for r,c in first))
        selection = patch_origins('source','backbone_select',graph,(8192,8192),shape)
        self.assertEqual(selection,patch_origins('source','backbone_select',{'nodes':[]},(8192,8192),shape))

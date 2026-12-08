import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from samroad_inference_adapter import query_pairs,author_full_inferencer,rectangular_patch_info,author_definitions


class SamroadQueryTests(unittest.TestCase):
    @unittest.skipUnless(Path('runs/vendor/sam_road/dataset.py').exists(),'Pinned author source not installed')
    def test_rectangular_window_grid_matches_author_on_square_and_covers_width(self):
        namespace={'np':np}
        author_definitions(Path('runs/vendor/sam_road/dataset.py'),{'get_patch_info_one_img'},namespace)
        expected=namespace['get_patch_info_one_img'](0,2048,64,512,16)
        self.assertEqual(rectangular_patch_info(0,(2048,2048),64,512,16),expected)
        rectangles=rectangular_patch_info(0,(1024,2048),64,512,16)
        self.assertEqual(len(rectangles),256)
        self.assertEqual(max(p[2][0] for p in rectangles),1984)
        self.assertEqual(max(p[2][1] for p in rectangles),960)
    def test_empty_queries_keep_declared_shapes(self):
        pairs,valid=query_pairs(np.empty((0,2)),SimpleNamespace(MAX_NEIGHBOR_QUERIES=16,NEIGHBOR_RADIUS=64))
        self.assertEqual(pairs.shape,(0,16,2))
        self.assertEqual(valid.shape,(0,16))

    def test_isolated_points_use_invalid_self_padding(self):
        pairs,valid=query_pairs(np.array([[0,0],[100,0]]),SimpleNamespace(MAX_NEIGHBOR_QUERIES=3,NEIGHBOR_RADIUS=64))
        self.assertFalse(valid.any())
        np.testing.assert_array_equal(pairs[:,:,0],pairs[:,:,1])

    def test_queries_preserve_radius_and_source_identity(self):
        points=np.array([[0,0],[3,4],[20,0]])
        pairs,valid=query_pairs(points,SimpleNamespace(MAX_NEIGHBOR_QUERIES=3,NEIGHBOR_RADIUS=6))
        self.assertEqual(set(map(tuple,pairs[valid])),{(0,1),(1,0)})
        self.assertFalse(np.any(pairs[valid,0]==pairs[valid,1]))

    @unittest.skipUnless(Path('runs/vendor/sam_road/inferencer.py').exists(),'Pinned author source not installed')
    def test_cache_instrumentation_preserves_original_empty_and_nonempty_predictions(self):
        class FakeModel:
            def __init__(self,score):self.score=score
            def infer_masks_and_img_features(self,rgb):
                b,h,w,_=rgb.shape
                return torch.full((b,h,w,2),self.score),torch.ones((b,2,2,2))
            def infer_toponet(self,features,points,pairs,valid):
                return torch.full((*valid.shape,1),.75)
        config=SimpleNamespace(INFER_BATCH_SIZE=1,SAMPLE_MARGIN=0,PATCH_SIZE=16,INFER_PATCHES_PER_EDGE=2,
                               ITSC_THRESHOLD=.248,ROAD_THRESHOLD=.364,ITSC_NMS_RADIUS=4,ROAD_NMS_RADIUS=6,
                               MAX_NEIGHBOR_QUERIES=16,NEIGHBOR_RADIUS=64,TOPO_THRESHOLD=.5)
        for score in (0.,.8):
            with self.subTest(score=score):
                captured={}
                original=author_full_inferencer('runs/vendor/sam_road',device='cpu')
                instrumented=author_full_inferencer('runs/vendor/sam_road',device='cpu',capture=captured)
                image=np.zeros((32,32,3),dtype=np.uint8)
                a=original(FakeModel(score),image,config);b=instrumented(FakeModel(score),image,config)
                for left,right in zip(a,b):np.testing.assert_array_equal(left,right)
                self.assertTrue(captured['covered'].all())
                np.testing.assert_allclose(captured['probability'],score)
                self.assertEqual(len(captured['edge_scores'])>0,score>0)


if __name__=='__main__':
    unittest.main()

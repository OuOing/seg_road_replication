import unittest
from unittest.mock import patch
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile

import numpy as np

from prepare_wildroad_training import extract_archive,patch_origins,raster_band,scaled_shape,source_roles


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

    def test_truncated_archive_requires_explicit_recovery_and_retains_only_complete_members(self):
        buffer=io.BytesIO()
        with tarfile.open(fileobj=buffer,mode='w:gz') as bundle:
            for name,size in [('first.jpg',200),('last.jpg',50000)]:
                info=tarfile.TarInfo(name)
                info.size=size
                bundle.addfile(info,io.BytesIO(np.random.default_rng(size).bytes(size)))
        content=buffer.getvalue()[:len(buffer.getvalue())//2]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'train.tar.gz').write_bytes(content)
            with patch('prepare_wildroad_training.SIZE',len(content)),patch('prepare_wildroad_training.SHA256',hashlib.sha256(content).hexdigest()):
                with self.assertRaises(EOFError):
                    extract_archive(root)
                _,result=extract_archive(root,allow_incomplete=True)
        self.assertFalse(result['archive_stream_complete'])
        self.assertEqual([r['name'] for r in result['complete_members']],['first.jpg'])

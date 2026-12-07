import tempfile
from pathlib import Path
import unittest

import torch

from finalize_wildroad_run import repair_owned_checkpoint


class CheckpointMetadataTests(unittest.TestCase):
    def test_owned_torch_version_metadata_becomes_weights_only_readable_without_changing_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            file=Path(directory)/'best.pt'
            tensor=torch.tensor([[1.,2.],[3.,4.]])
            torch.save({'model':{'weight':tensor},'protocol':{'torch_version':torch.__version__}},file)
            result=repair_owned_checkpoint(file)
            restored=torch.load(file,weights_only=True)
            self.assertTrue(torch.equal(restored['model']['weight'],tensor))
            self.assertIs(type(restored['protocol']['torch_version']),str)
            self.assertTrue(result['model_unchanged'])
            self.assertTrue(file.with_suffix('.before_metadata_fix.pt').exists())

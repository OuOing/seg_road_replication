"""Negative phase tests must finish before any curl process is launched."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT=Path(__file__).with_name('acquire_ood_curl.py').resolve()


class CurlAcquisitionGuards(unittest.TestCase):
    def fixture(self, root):
        out=root/'experiments/results/2026-12-11/ood_holdout';out.mkdir(parents=True)
        protocol={'sample_ids':list(range(13)),'samples':[],'revision':'fixed'}
        file=out/'protocol.json';file.write_text(json.dumps(protocol))
        return out,hashlib.sha256(file.read_bytes()).hexdigest()

    def run_phase(self, root, phase):
        result=subprocess.run([sys.executable,str(SCRIPT),'--phase',phase],cwd=root,
                              capture_output=True,text=True,timeout=5)
        self.assertNotEqual(result.returncode,0)
        self.assertFalse((root/f'experiments/results/2026-12-12/alternate_transport/{phase}_attempt.json').exists())
        return result

    def test_no_graphs_before_predictions_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            result=self.run_phase(root,'graphs')
            self.assertIn('predictions_frozen.json',result.stderr)
            self.assertFalse((root/'data/global_scale_ood_holdout').exists())

    def test_incomplete_predictions_do_not_unlock_graphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out,digest=self.fixture(root)
            (out/'predictions_frozen.json').write_text(json.dumps({'protocol_sha256_lf':digest,'records':[{'tile_id':i} for i in range(12)]}))
            result=self.run_phase(root,'graphs')
            self.assertIn('AssertionError',result.stderr)
            self.assertFalse((root/'data/global_scale_ood_holdout').exists())

    def test_existing_acquisition_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out,_=self.fixture(root)
            sentinel=out/'images_acquired.json';sentinel.write_text('protected acquisition')
            self.run_phase(root,'images')
            self.assertEqual(sentinel.read_text(),'protected acquisition')


if __name__=='__main__':unittest.main()

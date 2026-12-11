"""Phase guards must reject before loading weights or touching GT."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name('run_joint_native_pilot.py').resolve()


class JointPilotGuards(unittest.TestCase):
    def fixture(self, root):
        role_file = root / 'data/wildroad_train/source_roles.json'
        role_file.parent.mkdir(parents=True)
        role_file.write_text(json.dumps({'backbone_fit': ['data104', 'data10', 'data103']}))
        train_file = root / 'experiments/results/2026-12-08/target_alignment/summary.json'
        train_file.parent.mkdir(parents=True)
        train_file.write_text('{}')
        out = root / 'experiments/results/2026-12-11/joint_native_pilot'
        out.mkdir(parents=True)
        return out

    def run_phase(self, root, phase):
        result = subprocess.run([sys.executable, str(SCRIPT), '--phase', phase], cwd=root,
                                capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        return result

    def test_prediction_refuses_frozen_result_without_loading_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = self.fixture(root)
            sentinel = out / 'predictions_frozen.json'
            sentinel.write_bytes(b'protected predictions')
            before = hashlib.sha256(sentinel.read_bytes()).hexdigest()
            result = self.run_phase(root, 'predict')
            self.assertIn('Do not overwrite prior pilot predictions', result.stderr)
            self.assertEqual(before, hashlib.sha256(sentinel.read_bytes()).hexdigest())
            self.assertFalse((root / 'runs/samroad_domain_decoder').exists())

    def test_evaluation_requires_frozen_predictions_before_gt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = self.fixture(root)
            result = self.run_phase(root, 'evaluate')
            self.assertIn('FileNotFoundError', result.stderr)
            self.assertIn('predictions_frozen.json', result.stderr)
            self.assertFalse((out / 'summary.json').exists())
            self.assertFalse((root / 'data/wildroad_train/graphs_json').exists())

    def test_evaluation_preserves_existing_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = self.fixture(root)
            sentinel = out / 'summary.json'
            sentinel.write_bytes(b'protected label results')
            result = self.run_phase(root, 'evaluate')
            self.assertIn('Do not overwrite functional labels', result.stderr)
            self.assertEqual(sentinel.read_bytes(), b'protected label results')


if __name__ == '__main__':
    unittest.main()

"""An interrupted checkpoint write must preserve the previous complete file."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from train import save_checkpoint


class CheckpointAtomicityTests(unittest.TestCase):
    def test_failed_write_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "last.pt"
            save_checkpoint({"epoch": 1}, destination)
            previous = destination.read_bytes()

            def interrupted(checkpoint, path):
                Path(path).write_bytes(b"partial checkpoint")
                raise OSError("simulated interrupted write")

            with patch("train.torch.save", side_effect=interrupted):
                with self.assertRaises(OSError):
                    save_checkpoint({"epoch": 2}, destination)
            self.assertEqual(destination.read_bytes(), previous)
            save_checkpoint({"epoch": 2}, destination)
            self.assertEqual(torch.load(destination, weights_only=True)["epoch"], 2)
            self.assertFalse(destination.with_suffix(".pt.part").exists())


if __name__ == "__main__":
    unittest.main()

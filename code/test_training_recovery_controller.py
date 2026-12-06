"""The supervisor must not duplicate jobs or retry unrelated failures."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from watch_full_training import main


class TrainingRecoveryControllerTests(unittest.TestCase):
    def prepare(self, root, error="CalledProcessError(1, ['python', 'code/train.py'])"):
        (root / "status.json").write_text(json.dumps({"phase": "failed", "error": error}))
        (root / "initialization.json").write_text(json.dumps({"from_scratch": True}))
        (root / "stage_1.log").write_text("Traceback (most recent call last):\nRuntimeError: CUBLAS_STATUS_INTERNAL_ERROR\n")

    def test_stale_failure_during_startup_does_not_spawn_duplicate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.prepare(root)
            process = Mock(pid=123)
            process.poll.return_value = None

            def advance(seconds):
                if seconds == 3:
                    (root / "status.json").write_text(json.dumps({"phase": "complete"}))

            with patch("watch_full_training.subprocess.Popen", return_value=process) as start, \
                 patch("watch_full_training.time.sleep", side_effect=advance), \
                 patch("export_full_training_results.main") as export:
                main(root)
            start.assert_called_once()
            export.assert_called_once()
            self.assertEqual(len((root / "automatic_gpu_recoveries.jsonl").read_text().splitlines()), 1)

    def test_unrelated_error_does_not_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.prepare(root, "FileNotFoundError('checkpoint')")
            with patch("watch_full_training.subprocess.Popen") as start:
                main(root)
            start.assert_not_called()

    def test_recovery_limit_is_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.prepare(root)
            (root / "automatic_gpu_recoveries.jsonl").write_text('{}\n{}\n')
            with patch("watch_full_training.subprocess.Popen") as start:
                main(root)
            start.assert_not_called()

    def test_stop_marker_prevents_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.prepare(root)
            (root / "STOP_REQUESTED").touch()
            with patch("watch_full_training.subprocess.Popen") as start:
                main(root)
            start.assert_not_called()

    def test_latest_trace_overrides_older_cuda_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.prepare(root)
            with (root / "stage_1.log").open("a") as stream:
                stream.write("Traceback (most recent call last):\nValueError: invalid data\n")
            with patch("watch_full_training.subprocess.Popen") as start:
                main(root)
            start.assert_not_called()


if __name__ == "__main__":
    unittest.main()

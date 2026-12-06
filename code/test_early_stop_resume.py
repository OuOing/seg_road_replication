"""Resuming must not extend a run by forgetting its early-stop history."""

import unittest

from train import resumed_stale_epochs


class EarlyStopResumeTests(unittest.TestCase):
    def test_old_last_checkpoint_recovers_three_stale_epochs(self):
        self.assertEqual(resumed_stale_epochs({"epoch": 9}, {"epoch": 6}), 3)

    def test_best_checkpoint_starts_new_stage_without_stale_epochs(self):
        self.assertEqual(resumed_stale_epochs({"epoch": 6}, {"epoch": 6}), 0)

    def test_explicit_saved_counter_is_preserved(self):
        self.assertEqual(resumed_stale_epochs({"epoch": 12, "epochs_without_improvement": 4}, {"epoch": 6}), 4)

    def test_counter_reaches_declared_six_epoch_limit(self):
        self.assertEqual(resumed_stale_epochs({"epoch": 12}, {"epoch": 6}), 6)


if __name__ == "__main__":
    unittest.main()

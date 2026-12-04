import unittest

import numpy as np

from calibrate_connections import probability_metrics, select_risk_threshold
from predicted_endpoint_benchmark import labeled_candidates, predicted_pairs


class PredictedEndpointTests(unittest.TestCase):
    def test_labels_do_not_change_prediction_candidates(self):
        probability = np.full((192, 192), .1)
        probability[96, 32:72] = .9
        probability[96, 112:160] = .9
        candidates = predicted_pairs(probability, np.random.default_rng(42))
        target = np.zeros_like(probability, dtype=bool)
        target[96, 32:160] = True
        pcs = np.full((8, 192, 192), .5)
        connected = labeled_candidates(probability, pcs, target, candidates)
        empty = labeled_candidates(probability, pcs, np.zeros_like(target), candidates)
        self.assertGreater(len(candidates), 0)
        self.assertTrue(all(row["label"] == 1 for row in connected))
        self.assertTrue(all(row["label"] == 0 for row in empty))
        self.assertTrue(any(not row["pred_connected"] for row in connected))
        self.assertEqual(
            [(row["start_row"], row["start_column"], row["end_row"], row["end_column"]) for row in connected],
            [(row["start_row"], row["start_column"], row["end_row"], row["end_column"]) for row in empty],
        )

    def test_risk_rule_rejects_small_or_inaccurate_acceptance_sets(self):
        self.assertIsNone(select_risk_threshold(np.ones(29), np.full(29, .95)))
        self.assertIsNone(select_risk_threshold(np.zeros(40), np.full(40, .95)))
        selected = select_risk_threshold(np.ones(40), np.full(40, .95))
        self.assertEqual(selected["accepted"], 40)

    def test_fixed_coordinates_on_background_are_not_connected(self):
        probability = np.zeros((64, 64))
        records = labeled_candidates(probability, np.zeros((8, 64, 64)),
                                     probability.astype(bool), [((20, 20), (40, 40))])
        self.assertEqual(records[0]["pred_connected"], 0)

    def test_perfect_probabilities_have_zero_calibration_error(self):
        labels = np.array([0, 1, 0, 1])
        metrics = probability_metrics(labels, labels.astype(float))
        self.assertEqual(metrics["brier"], 0)
        self.assertEqual(metrics["ece"], 0)


if __name__ == "__main__":
    unittest.main()

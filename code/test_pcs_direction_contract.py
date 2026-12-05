"""Asymmetric examples distinguish content shifts from queried neighbors."""

import unittest

import numpy as np
import torch

from pcs import generate_pcs_labels_numpy, generate_pcs_labels_pytorch
from pcs import reverse_mapping_numpy, reverse_mapping_pytorch


class PCSDirectionContractTests(unittest.TestCase):
    def test_channel_zero_queries_bottom_right(self):
        mask = np.zeros((7, 7), dtype=np.uint8)
        mask[2, 2] = mask[4, 4] = 1
        labels = generate_pcs_labels_numpy(mask, r=2)
        self.assertEqual(labels[0, 2, 2], 1)
        self.assertEqual(labels[7, 2, 2], 0)
        self.assertEqual(labels[7, 4, 4], 1)
        np.testing.assert_array_equal(labels, generate_pcs_labels_pytorch(torch.tensor(mask), r=2).numpy())

    def test_two_pixel_pair_round_trip_has_no_ghost_pixels(self):
        for radius in (1, 2):
            mask = np.zeros((7, 7), dtype=np.uint8)
            mask[2, 2] = mask[2 + radius, 2 + radius] = 1
            labels = generate_pcs_labels_numpy(mask, r=radius)
            np.testing.assert_array_equal(reverse_mapping_numpy(labels, r=radius), mask)
            tensor = torch.tensor(labels, dtype=torch.float32)
            np.testing.assert_array_equal(reverse_mapping_pytorch(tensor, r=radius).numpy(), mask)
            batch = torch.stack((tensor, torch.zeros_like(tensor)))
            reconstructed = reverse_mapping_pytorch(batch, r=radius).numpy()
            np.testing.assert_array_equal(reconstructed[0], mask)
            self.assertFalse(reconstructed[1].any())

    def test_isolated_road_pixel_cannot_be_recovered_from_connections(self):
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[2, 2] = 1
        labels = generate_pcs_labels_numpy(mask, r=1)
        self.assertFalse(labels.any())
        self.assertFalse(reverse_mapping_numpy(labels, r=1).any())

    def test_random_masks_recover_exactly_pixels_with_a_supported_neighbor(self):
        mask = (np.random.default_rng(42).random((9, 11)) < .3).astype(np.uint8)
        expected = np.zeros_like(mask)
        for y, x in np.argwhere(mask):
            for dy in (-2, 0, 2):
                for dx in (-2, 0, 2):
                    if (dy or dx) and 0 <= y + dy < 9 and 0 <= x + dx < 11 and mask[y + dy, x + dx]:
                        expected[y, x] = 1
        labels = generate_pcs_labels_numpy(mask, r=2)
        np.testing.assert_array_equal(reverse_mapping_numpy(labels, r=2), expected)
        np.testing.assert_array_equal(reverse_mapping_pytorch(torch.tensor(labels).float(), r=2).numpy(), expected)


if __name__ == "__main__":
    unittest.main()

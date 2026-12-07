import unittest

import numpy as np

from wildroad_scale_match import context_box, restore_region


class ScaleMatchTests(unittest.TestCase):
    def test_context_preserves_original_roi_coordinates(self):
        x0, y0, x1, y1 = context_box(1921, 3584, 4867, 8192)
        self.assertEqual((x0 + 321, y0 + 321), (3584, 1921))
        self.assertEqual((x1 - x0, y1 - y0), (1667, 1667))

    def test_bounds_are_not_silently_padded(self):
        with self.assertRaises(ValueError):
            context_box(100, 100, 2000, 2000)

    def test_probability_orientation_and_range_survive_restoration(self):
        probability = np.tile(np.linspace(0, 1, 512, dtype=np.float32), (512, 1))
        region = restore_region(probability)
        self.assertEqual(region.shape, (1024, 1024))
        self.assertTrue(np.all(np.diff(region[500]) >= 0))
        np.testing.assert_array_equal(region[0], region[-1])
        self.assertTrue(0 <= region.min() <= region.max() <= 1)


if __name__ == "__main__":
    unittest.main()

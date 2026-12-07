import unittest
from unittest.mock import patch

from finetune_wildroad import BudgetExceeded,DeadlineLoader


class DomainBudgetTests(unittest.TestCase):
    def test_before_deadline_preserves_all_batches(self):
        with patch('finetune_wildroad.time.monotonic',return_value=1.):
            loader = DeadlineLoader([1,2,3],2.)
            self.assertEqual(len(loader),3)
            self.assertEqual(list(loader),[1,2,3])

    def test_deadline_raises_instead_of_reporting_partial_epoch_complete(self):
        with patch('finetune_wildroad.time.monotonic',side_effect=[1.,3.]):
            iterator = iter(DeadlineLoader([1,2,3],2.))
            self.assertEqual(next(iterator),1)
            with self.assertRaises(BudgetExceeded):
                next(iterator)

"""Grouping must preserve endpoint alignment, original ordering and unknowns."""
import unittest
import numpy as np
from audit_ood_bridge_effects import grouped_queries


class GroupingControls(unittest.TestCase):
    def test_reversed_endpoints_share_pair_without_changing_rows(self):
        comp=np.asarray([0,0,1,1]);matched=np.arange(4);reference=np.where(comp[:,None]==comp[None,:],1.,np.inf)
        pool=[{'first':0,'last':3},{'first':2,'last':1},{'first':1,'last':3}]
        values=list(grouped_queries(pool,comp,matched,reference,2,comp,np.arange(4)))
        self.assertEqual([v[0] for v in values],[0,1,2])
        for j,row,a,b,left,right,ref,added in values:
            self.assertEqual(row,pool[j]);self.assertEqual(comp[a],0);self.assertEqual(comp[b],1)
            np.testing.assert_array_equal(left,[0,1]);np.testing.assert_array_equal(right,[2,3])
            self.assertTrue(np.isinf(ref).all());self.assertEqual(added,4)
        self.assertEqual(pool[1],{'first':2,'last':1})

    def test_empty_matched_side_is_retained(self):
        comp=np.asarray([0,0,1,1]);matched=np.asarray([0,1]);reference=np.ones((2,2))
        values=list(grouped_queries([{'first':0,'last':2}],comp,matched,reference,2,np.asarray([0,0]),np.arange(2)))
        self.assertEqual(len(values),1)
        self.assertEqual(values[0][6].shape,(2,0));self.assertEqual(values[0][7],0)


if __name__=='__main__':unittest.main()

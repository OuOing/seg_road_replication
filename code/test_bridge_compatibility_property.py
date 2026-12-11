from itertools import product
import unittest
from component_damage_audit import ConnectivityDamageCounter


class BridgeCompatibilityPropertyTest(unittest.TestCase):
    def test_zero_new_pairs_iff_same_single_reference_component(self):
        histograms=[h for h in product(range(3),repeat=3) if sum(h)>0]
        for left in histograms:
            a=[k for k,n in enumerate(left) for _ in range(n)]
            for right in histograms:
                b=[k for k,n in enumerate(right) for _ in range(n)]
                labels=a+b;counter=ConnectivityDamageCounter(2,[0]*len(a)+[1]*len(b),labels,list(range(len(labels))))
                added,_=counter.link(0,1)
                self.assertEqual(added,sum(x!=y for x in a for y in b))
                self.assertEqual(added==0,len(set(a))==len(set(b))==1 and a[0]==b[0])

    def test_empty_side_has_no_observed_pairs(self):
        counter=ConnectivityDamageCounter(2,[0,0],[0,1],[10,11])
        added,witness=counter.link(0,1)
        self.assertEqual(added,0);self.assertIsNone(witness)


if __name__=='__main__':unittest.main()

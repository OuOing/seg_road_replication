import unittest

from audit_repair_set_interactions import minimal_damaging_subset
from component_damage_audit import ConnectivityDamageCounter


class RepairSetInteractionTests(unittest.TestCase):
    def test_zero_individual_damage_does_not_imply_zero_set_damage(self):
        candidates={0:[(0,1)],1:[(1,2)],2:[(3,3)]}
        def damage(indices):
            counter=ConnectivityDamageCounter(4,[0,2],[0,1],[100,200])
            for i in indices:
                for a,b in candidates[i]:counter.link(a,b)
            return counter.new_pairs
        self.assertEqual(damage([0]),0);self.assertEqual(damage([1]),0)
        self.assertEqual(damage([0,1]),1)
        self.assertEqual(minimal_damaging_subset([0,1,2],damage),[0,1])
        self.assertEqual(minimal_damaging_subset([0,2],damage),[])

    def test_inclusion_minimal_witness_can_have_three_paths(self):
        def damage(indices):return int({0,1,2}.issubset(indices))
        self.assertEqual(minimal_damaging_subset([0,1,2,3],damage),[0,1,2])


if __name__=='__main__':unittest.main()

import unittest

from audit_policy_conditioning import structural_change


class StructuralChangeTest(unittest.TestCase):
    def test_removed_bridge_can_be_replaced_by_another_route(self):
        result=structural_change(4,[(0,1),(1,2),(2,3)],[(0,1),(0,2)])
        self.assertEqual(result['removed_baseline_bridges'],2)
        self.assertEqual(result['removed_edge_endpoints_disconnected'],1)
        self.assertEqual(result['promoted'],1)
        self.assertEqual(result['selected_components_including_isolates'],2)


if __name__=='__main__':unittest.main()

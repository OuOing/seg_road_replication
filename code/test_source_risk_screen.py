import json
import unittest

from source_risk_screen import calibrate,loss_bounds


class SourceRiskScreenTests(unittest.TestCase):
    def test_nested_bounds_keep_empty_sources_in_denominator(self):
        result=loss_bounds([.9,.8,.7],[1,0,0],[1,1,0],['a','a','b'],['a','b','c'],.75)
        self.assertEqual(result['accepted'],2)
        self.assertEqual((result['false_count_min'],result['false_count_max']),(0,1))
        self.assertEqual(result['source_loss_max'],[1,0,0])
        self.assertEqual(result['mean_source_loss_max'],1/3)

    def test_grid_selects_strictly_above_highest_error_with_eleven_sources(self):
        sources=[str(i) for i in range(11)]
        result=calibrate([.52,.92],[0,1],[1,1],['0','1'],sources)
        self.assertEqual(result['selected']['threshold'],.55)
        self.assertEqual(result['selected']['accepted'],1)
        self.assertEqual(result['selected']['crc_style_corrected_upper'],1/12)
        self.assertFalse(result['repair_gate'])

    def test_candidate_multiplicity_does_not_inflate_source_count(self):
        result=loss_bounds([.9]*10,[0]*10,[0]*10,['a']*10,['a','b'],.5)
        self.assertEqual(result['false_count_max'],10)
        self.assertEqual(result['source_loss_max'],[1,0])

    def test_insufficient_sample_correction_uses_explicit_abstention(self):
        result=calibrate([1.],[0],[0],['a'],['a'],alpha=.01)
        self.assertEqual(result['selection'],'known_zero_acceptance_fallback')
        self.assertEqual(result['selected']['accepted'],0)
        self.assertIsNone(result['selected']['false_fraction_max'])

    def test_rejects_nonnested_labels(self):
        with self.assertRaises(ValueError):
            loss_bounds([.5],[1],[0],['a'],['a'],.2)

    def test_rejects_fractional_labels_without_silent_integer_cast(self):
        with self.assertRaises(ValueError):
            loss_bounds([.5],[.5],[1],['a'],['a'],.2)

    def test_screen_is_json_serializable_with_accepted_sources(self):
        result=calibrate([.9],[1],[1],['a'],['a'])
        self.assertEqual(json.loads(json.dumps(result))['selected']['accepted_sources'],0)

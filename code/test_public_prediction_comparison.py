"""Public score checks must preserve directional max and reject incomplete outputs."""
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from compare_prediction_to_public_scores import compare


class PublicPredictionChecks(unittest.TestCase):
    def setUp(self):
        parent=Path(__file__).resolve().parents[1]/'runs/public_prediction_tests';parent.mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=parent);self.root=Path(self.temp.name)
        assert self.root.resolve().is_relative_to(parent.resolve());self.addCleanup(self.temp.cleanup)
        self.base=self.root/'baseline.npz';self.other=self.root/'alternate.npz'
        self.edges=np.array([[0,1],[1,0],[1,2]])
        np.savez(self.base,query_edges=self.edges,edge_scores=[.7,.8,.2],points_rc=np.zeros((3,2)),accepted_undirected_edges=[[0,1]])
        np.savez(self.other,query_edges=self.edges,edge_scores=[.1,.9,.3])
        with gzip.open(self.root/'candidates.csv.gz','wt',newline='') as f:
            w=csv.writer(f);w.writerow(['source','first','last','score_max','native_path']);w.writerows([['ood_0',0,1,.8,.9],['ood_0',1,2,.2,.3]])
        (self.root/'summary.json').write_text(json.dumps({'records':[{'source':'ood_0','nodes':3,'baseline_edges':1}]}))

    def test_max_of_both_directions_without_any_gt_columns(self):
        r=compare(self.base,self.other,0,self.root);self.assertTrue(r['all_passed']);self.assertEqual(r['score_values_compared'],4)

    def test_changed_head_score_is_rejected(self):
        np.savez(self.other,query_edges=self.edges,edge_scores=[.1,.91,.3])
        with self.assertRaisesRegex(ValueError,'score differs'):compare(self.base,self.other,0,self.root)

    def test_missing_candidate_is_rejected(self):
        np.savez(self.other,query_edges=self.edges[:2],edge_scores=[.1,.9])
        with self.assertRaisesRegex(ValueError,'IDs differ'):compare(self.base,self.other,0,self.root)


if __name__=='__main__':unittest.main()

"""Replay saved OOD bridge effects and score provenance without GT or models."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time
from sklearn.metrics import average_precision_score


def read(path):
    with gzip.open(path,'rt',newline='') as f:return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path);args=parser.parse_args()
    begin=time.monotonic();root=Path(__file__).resolve().parents[1]
    folder=root/'experiments/results/2026-12-12/ood_bridge_grouped';summary=json.loads((folder/'summary.json').read_text())
    rows=read(folder/'candidates.csv.gz');source_folder=root/'experiments/results/2026-12-11/ood_holdout'
    scores={(r['source'],int(r['first']),int(r['last'])):r for r in read(source_folder/'candidates.csv.gz')}
    assert len(rows)==summary['candidate_count']==15221
    keys={(r['source'],int(r['first']),int(r['last'])) for r in rows};assert len(keys)==len(rows)
    for row in rows:
        if time.monotonic()-begin>30:raise TimeoutError('Thirty-second saved-effect replay limit')
        old=scores[row['source'],int(row['first']),int(row['last'])]
        for field in ('score_max','native_path','matched_geometry','label4','label8'):assert row[field]==old[field]
        assert float(row['score_max'])<=.5
        observable=int(row['left_controls'])>0 and int(row['right_controls'])>0
        assert observable==(row['observable']=='True')
        assert int(row['observed_pairs'])==int(row['left_controls'])*int(row['right_controls'])
        if observable:
            functional=int(int(row['recovered_positive_pairs'])>0 and int(row['new_false_reachable_pairs'])==0 and float(row['maximum_shortening_loss'])<=1e-8)
            gain=int(functional==1 and float(row['positive_pair_error_reduction_sum'])>1e-12)
            assert functional==int(row['functional']) and gain==int(row['positive_gain_functional'])
            assert int(row['joint4_finite'])==int(functional and row['label4']=='1')
            assert int(row['joint4_gain'])==int(gain and row['label4']=='1')
        else:
            assert all(row[key]=='' for key in ('functional','positive_gain_functional','joint4_finite','joint4_gain'))
    observed=[r for r in rows if r['observable']=='True'];path=[r for r in observed if r['label4']=='1']
    totals={'observable':len(observed),'unobservable':len(rows)-len(observed),
        'functional_positive':sum(r['functional']=='1' for r in rows),'positive_gain_functional':sum(r['positive_gain_functional']=='1' for r in rows),
        'path4_positive_all':sum(r['label4']=='1' for r in rows),'path4_positive_observed':len(path),
        'joint4_finite':sum(r['joint4_finite']=='1' for r in rows),'joint4_gain':sum(r['joint4_gain']=='1' for r in rows),
        'path4_new_false_candidates':sum(int(r['new_false_reachable_pairs'])>0 for r in path),
        'path4_shortening_candidates':sum(float(r['maximum_shortening_loss'])>1e-8 for r in path),
        'path4_false_candidates_with_mixed_side':sum(int(r['new_false_reachable_pairs'])>0 and max(int(r['left_reference_components']),int(r['right_reference_components']))>1 for r in path)}
    assert all(summary[key]==value for key,value in totals.items())
    for record in summary['records']:
        current=[r for r in rows if r['source']==record['source']]
        assert len(current)==record['pool'] and sum(r['observable']=='True' for r in current)==record['observable']
        for key,field in [('functional_positive','functional'),('joint4_finite','joint4_finite'),('joint4_gain','joint4_gain')]:assert sum(r[field]=='1' for r in current)==record[key]
    aps={name:float(average_precision_score([int(r['functional']) for r in observed],[float(r[name]) for r in observed])) for name in ('score_max','matched_geometry','native_path')}
    error=max(abs(aps[name]-summary['functional_ranking_ap'][name]) for name in aps);assert error<1e-12
    validation=json.loads((folder/'nonempty_dijkstra_validation.json').read_text());assert validation['all_passed'] and validation['additional_nonempty_checks']==65
    result={'all_passed':True,'sources':len(summary['records']),'candidates':len(rows),**totals,
        'observed_path_harm_union':sum(int(r['new_false_reachable_pairs'])>0 or float(r['maximum_shortening_loss'])>1e-8 for r in path),
        'functional_ranking_ap':aps,'maximum_ap_error':error,'actual_nonempty_validation_record_checked':True,
        'scope':'Saved effects/events/counts and score provenance replay; does not independently recompute GT distances',
        'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'summary.json',folder/'candidates.csv.gz')},'wall_seconds':time.monotonic()-begin}
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        if args.out.exists():raise FileExistsError('Existing public bridge replay')
        args.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':main()

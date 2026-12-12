"""CPU-only OOD artifact replay using versioned scores; no GT/images/weights/CUDA.

This verifies saved proxy scores and graph construction, not the correctness of GT.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from audit_ood_holdout import components, measures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parents[1]/'experiments/results/2026-12-11/ood_holdout')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    begin = time.monotonic()
    summary = json.loads((args.results/'summary.json').read_text())
    with gzip.open(args.results/'candidates.csv.gz','rt',newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == summary['all_candidate_count']
    errors, graph_checks = [], 0
    def check(actual, expected):
        for key,value in actual.items():
            if value is None:assert expected[key] is None
            else:
                error = abs(value-expected[key]);assert error < 1e-10
                errors.append(float(error))
    names = ('score_max','matched_platt','matched_geometry','native_path')
    sources = {r['source'] for r in rows}
    assert sources == {r['source'] for r in summary['records']} and len(sources)==13
    per = {name:[] for name in names}
    for record in summary['records']:
        if time.monotonic()-begin > 30:raise TimeoutError('Public replay exceeded thirty seconds')
        current = [r for r in rows if r['source']==record['source']]
        assert len(current)==record['queries']
        y = [int(r['label4']) for r in current];y8 = [int(r['label8']) for r in current]
        assert all(a<=b for a,b in zip(y,y8))
        for name in names:
            p = np.asarray([float(r[name]) for r in current])
            m = measures(y,p);per[name].append(m)
            check(m,record['metrics'][name]['strict']);check(measures(y8,p),record['metrics'][name]['relaxed'])
            assert int((p>.5).sum())==record['metrics'][name]['accepted']
            assert int(((p>.5)&(np.asarray(y)==0)).sum())==record['metrics'][name]['accepted_strict_negative']
        # A raw score above .5 exactly defines the cached original edge set.
        pair = lambda r:(int(r['first']),int(r['last']))
        base = [pair(r) for r in current if float(r['score_max'])>.5]
        assert len(base)==record['baseline_edges'] and len(set(map(pair,current)))==len(current)
        n = record['nodes'];base_count = components(n,base)
        for condition in ('native_path_same_k','matched_geometry_same_k','native_path_05'):
            score = 'matched_geometry' if condition.startswith('matched_geometry') else 'native_path'
            selected = sorted(current,key=lambda r:(-float(r[score]),*pair(r)))[:len(base)] if condition.endswith('same_k') else [r for r in current if float(r[score])>.5]
            edges = [pair(r) for r in selected]
            expected = record['graph_structure'][condition]
            assert len(edges)==expected['selected_edges']
            assert base_count==expected['baseline_components_including_isolates']
            assert components(n,edges)==expected['selected_components_including_isolates']
            graph_checks+=1
    for name in names:
        check(measures([int(r['label4']) for r in rows],[float(r[name]) for r in rows]),summary['models'][name]['pooled'])
        check({key:float(np.mean([r[key] for r in per[name] if r[key] is not None])) for key in ('ap','brier','ece10')},summary['models'][name]['macro'])
    result = {'all_passed':True,'sources':len(sources),'queries':len(rows),'graph_conditions_checked':graph_checks,'maximum_metric_error':max(errors),
              'scope':'Saved labels/scores and graph-construction replay; not independent GT validation',
              'assets_read':['summary.json','candidates.csv.gz'],'images_weights_gt_cuda_required':False,
              'input_sha256':{p:hashlib.sha256((args.results/p).read_bytes()).hexdigest() for p in ('summary.json','candidates.csv.gz')},'wall_seconds':time.monotonic()-begin}
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        if args.out.exists():raise FileExistsError('Existing public replay record')
        args.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':main()

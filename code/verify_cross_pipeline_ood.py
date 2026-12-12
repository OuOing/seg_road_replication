"""Replay new functional results from fixed distance caches; check SAM path labels."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time
import numpy as np


def main():
    started=time.monotonic();folder=Path('experiments/results/2026-12-12/cross_pipeline_ood_typed')
    out=folder/'verification.json'
    if out.exists():raise FileExistsError('Preserve original functional verification')
    summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'));assert summary['all_thirteen_completed']
    with gzip.open('experiments/results/2026-12-11/ood_holdout/candidates.csv.gz','rt',newline='') as f:
        public={(r['source'],int(r['first']),int(r['last'])):r for r in csv.DictReader(f)}
    fingerprints={};checks=0;sam_events=0;maximum=0.
    for record in summary['records']:
        file=Path('runs/cross_pipeline_ood_typed')/(record['source']+'_control_distances.npz')
        fingerprints[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
        with np.load(file,allow_pickle=False) as z:
            reference=z['reference'];n=record['common_controls'];assert reference.shape==(n,n)
            a,b=np.triu_indices(n,1);ref=reference[a,b];positive=np.isfinite(ref)&(ref>0)
            for name,prefix in [('SegRoad','seg'),('SAM_Road','sam')]:
                before,after=z[prefix+'_before'][a,b],z[prefix+'_after'][a,b]
                assert np.all(after<=before+1e-7) and not any(np.isnan(x).any() for x in (ref,before,after))
                def errors(values):
                    p=values[positive];truth=ref[positive];result=np.ones(len(p));finite=np.isfinite(p)
                    result[finite]=np.minimum(1,np.abs(p[finite]-truth[finite])/truth[finite]);return result
                old,new=errors(before),errors(after);loss=np.zeros(len(ref))
                finite=positive&np.isfinite(after)
                loss[finite]=np.maximum(0,np.minimum(1,(np.minimum(before[finite],ref[finite])-after[finite])/ref[finite]))
                incorrect=~np.isfinite(ref)&~np.isfinite(before)&np.isfinite(after);loss[incorrect]=1
                actual={'positive_pairs':int(positive.sum()),'negative_pairs':int((~np.isfinite(ref)).sum()),
                    'new_false_reachable_pairs':int(incorrect.sum()),
                    'recovered_positive_pairs':int((positive&~np.isfinite(before)&np.isfinite(after)).sum()),
                    'maximum_loss':float(loss.max()),'maximum_shortening_loss':float(np.where(positive,loss,0).max()),
                    'baseline_mean_clipped_error':float(old.mean()),'after_mean_clipped_error':float(new.mean()),
                    'mean_distance_error_improvement':float((old-new).mean())}
                for key,value in actual.items():
                    error=abs(value-record['outcomes'][name][key]);maximum=max(maximum,error)
                    assert error<1e-12,(record['source'],name,key,error);checks+=1
        events=record['selected_path_support']['SAM_Road']['events_in_selection_order']
        for edge,event in zip(record['sam_selected_edges'],events,strict=True):
            row=public[(record['source'],*edge)]
            assert event['path4']==int(row['label4']) and event['path8']==int(row['label8']);sam_events+=2
    rows=[]
    for name in ('SegRoad','SAM_Road'):
        current=[r['outcomes'][name] for r in summary['records']]
        rows.append({'pipeline':name,'sources':len(current),'common_controls':sum(r['common_controls'] for r in summary['records']),
            'clipped_original_controls':sum(r['clipped_original_nodes'] for r in summary['records']),
            'added_paths':sum(r['accepted_each'] for r in summary['records']),
            **{key:sum(r[key] for r in current) for key in ('positive_pairs','negative_pairs','recovered_positive_pairs','new_false_reachable_pairs')},
            'sources_with_shortening':sum(r['maximum_shortening_loss']>1e-8 for r in current),
            'sources_with_any_damage':sum(r['maximum_loss']>1e-8 for r in current),
            'sources_with_negative_denominator':sum(r['negative_pairs']>0 for r in current),
            'selected_path4_positive':sum(r['selected_path_support'][name]['positive4'] for r in summary['records']),
            'selected_path8_positive':sum(r['selected_path_support'][name]['positive8'] for r in summary['records']),
            **summary['macro'][name]})
    report={'all_passed':True,'sources':len(summary['records']),'functional_values_checked':checks,
        'selected_sam_path_labels_compared_to_frozen_public_csv':sam_events,'maximum_absolute_metric_error':maximum,
        'distance_cache_sha256':fingerprints,'aggregate':rows,'seconds':time.monotonic()-started,
        'scope':'Cached distance/event arithmetic replay and published SAM path-label comparison; not new GT validity or GPU inference'}
    out.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='distance_cache_sha256'}))


if __name__=='__main__':main()

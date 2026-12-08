"""Compare fixed native scores and numerical calibration maps without fitting."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score

from analyze_samroad_native_confidence import metric


def calibrated(rows, numeric):
    raw=np.asarray([float(r['score_max']) for r in rows]);z=np.clip(raw,1e-6,1-1e-6)
    x=np.asarray([[np.log(z[i]/(1-z[i])),float(r['endpoint_min']),float(r['straight_mean']),np.log1p(float(r['length_m']))] for i,r in enumerate(rows)])
    result={}
    for name,m in numeric.items():
        values=(x[:,m['columns']]-np.asarray(m['mean']))/np.asarray(m['scale'])
        result[name]=expit(values@np.asarray(m['coefficient'])[0]+m['intercept'][0])
    return result


def read_csv(file):
    opener=gzip.open if str(file).endswith('.gz') else open
    with opener(file,'rt',newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--candidates',default='experiments/results/2026-12-08/samroad_native_confidence/candidates.csv.gz')
    parser.add_argument('--scores',default='experiments/results/2026-12-08/target_alignment_native/predictions.csv.gz')
    parser.add_argument('--out',default='experiments/results/2026-12-08/alignment_comparison');args=parser.parse_args()
    begin=time.monotonic();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Do not overwrite comparison evidence')
    numeric_file=Path('experiments/results/2026-12-08/matched_calibration/models_numeric.json');numeric=json.loads(numeric_file.read_text())
    replay_rows=read_csv('runs/matched_calibration/features.csv');replay=calibrated(replay_rows,numeric)
    # Independent numeric serialization check against the actual fitted estimators.
    raw=np.asarray([float(r['score_max']) for r in replay_rows]);z=np.clip(raw,1e-6,1-1e-6)
    x=np.asarray([[np.log(z[i]/(1-z[i])),float(r['endpoint_min']),float(r['straight_mean']),np.log1p(float(r['length_m']))] for i,r in enumerate(replay_rows)])
    model_hashes={};replay_errors={}
    for name,m in numeric.items():
        file=Path('runs/matched_calibration')/(name+'.joblib');model=joblib.load(file)
        error=float(np.max(np.abs(model.predict_proba(x[:,m['columns']])[:,1]-replay[name])))
        assert error<1e-10;replay_errors[name]=error;model_hashes[name]=hashlib.file_digest(file.open('rb'),'sha256').hexdigest()
    rows=read_csv(args.candidates);scored=read_csv(args.scores)
    key=lambda r:(r['source'],int(r['first']),int(r['last']))
    lookup={key(r):r for r in scored};assert len(lookup)==len(scored)==len(rows)
    assert set(lookup)==set(map(key,rows))
    labels=np.asarray([r['graph_supported_proxy_4m']=='True' for r in rows],dtype=int)
    relaxed=np.asarray([r['graph_supported_proxy_8m']=='True' for r in rows],dtype=int)
    assert all(int(lookup[key(r)]['label4'])==labels[i] and int(lookup[key(r)]['label8'])==relaxed[i] for i,r in enumerate(rows))
    base=np.asarray([float(r['score_max']) for r in rows]);assert np.max(np.abs(base-np.asarray([float(lookup[key(r)]['baseline']) for r in rows])))<1e-12
    probabilities={'baseline':base,**calibrated(rows,numeric),'native_path':np.asarray([float(lookup[key(r)]['native_path']) for r in rows])}
    sources=np.asarray([r['source'] for r in rows]);names=sorted(set(sources));groups=[np.flatnonzero(sources==s) for s in names]
    def operating(p,y,y8,indices):
        selected=p[indices]>.5;truth=y[indices];loose=y8[indices]
        return {'n':len(indices),'accepted':int(selected.sum()),'strict_negative':int(((truth==0)&selected).sum()),
                'relaxed_negative':int(((loose==0)&selected).sum()),'strict_positive':int(((truth==1)&selected).sum()),
                'strict_positive_recall':float(((truth==1)&selected).sum()/truth.sum()) if truth.sum() else None}
    def summary(p):
        per={s:metric(labels[i],p[i]) for s,i in zip(names,groups)}
        return {'strict':metric(labels,p),'relaxed':metric(relaxed,p),'sources':per,
                'macro':{k:float(np.mean([v[k] for v in per.values() if v[k] is not None])) for k in ('ap','brier','ece10')},
                'threshold_05':operating(p,labels,relaxed,np.arange(len(rows))),
                'threshold_05_sources':{s:operating(p,labels,relaxed,i) for s,i in zip(names,groups)}}
    summaries={name:summary(p) for name,p in probabilities.items()};matched={name:[] for name in probabilities}
    for s,i in zip(names,groups):
        k=int((base[i]>.5).sum())
        for name,p in probabilities.items():
            chosen=np.asarray(sorted(i,key=lambda j:(-p[j],int(rows[j]['first']),int(rows[j]['last'])))[:k],dtype=int)
            matched[name].append({'source':s,'k':k,'strict_positive':int(labels[chosen].sum()),'strict_negative':int((1-labels[chosen]).sum()),
                                  'relaxed_negative':int((1-relaxed[chosen]).sum())})
    differences={name:{k:[] for k in ('pooled_ap','pooled_brier','macro_ap','macro_brier')} for name in ('baseline','matched_platt','matched_geometry')}
    rng=np.random.default_rng(20261208)
    source_metrics={name:np.asarray([[metric(labels[i],p[i])[k] for k in ('ap','brier')] for i in groups],dtype=float) for name,p in probabilities.items()}
    for _ in range(1000):
        if time.monotonic()-begin>180:raise TimeoutError('Three-minute cached comparison budget')
        draws=rng.integers(0,len(groups),len(groups));chosen=np.concatenate([groups[i] for i in draws]);y=labels[chosen]
        cp=probabilities['native_path'][chosen];c_ap=average_precision_score(y,cp) if len(np.unique(y))==2 else None
        for name,d in differences.items():
            p=probabilities[name][chosen]
            if c_ap is not None:d['pooled_ap'].append(float(c_ap-average_precision_score(y,p)))
            d['pooled_brier'].append(float(np.mean((cp-y)**2-(p-y)**2)))
            delta=source_metrics['native_path'][draws]-source_metrics[name][draws]
            d['macro_ap'].append(float(np.nanmean(delta[:,0])));d['macro_brier'].append(float(np.nanmean(delta[:,1])))
    records=[{'source':r['source'],'first':r['first'],'last':r['last'],'label4':int(labels[i]),'label8':int(relaxed[i]),**{name:float(p[i]) for name,p in probabilities.items()}} for i,r in enumerate(rows)]
    import io
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    raw=stream.getvalue().encode('utf-8');(out/'predictions.csv.gz').write_bytes(gzip.compress(raw,mtime=0))
    report={'scope':'Frozen native queries; no fitting or threshold selection in this analysis','models':summaries,'matched_count_sources':matched,
            'matched_count_totals':{name:{k:sum(r[k] for r in records) for k in ('k','strict_positive','strict_negative','relaxed_negative')} for name,records in matched.items()},
            'paired_source_bootstrap_native_minus_control':{name:{k:{'mean':float(np.mean(v)),'ci95':np.quantile(v,[.025,.975]).tolist()} for k,v in ds.items()} for name,ds in differences.items()},
            'numeric_model_replay_max_error':replay_errors,'model_sha256':model_hashes,'numeric_sha256':hashlib.sha256(numeric_file.read_bytes()).hexdigest(),
            'candidate_file_sha256':hashlib.sha256(Path(args.candidates).read_bytes()).hexdigest(),'score_file_sha256':hashlib.sha256(Path(args.scores).read_bytes()).hexdigest(),
            'raw_predictions_sha256':hashlib.sha256(raw).hexdigest(),'wall_seconds':time.monotonic()-begin}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'models':{k:{'strict':v['strict'],'macro':v['macro'],'threshold':v['threshold_05']} for k,v in summaries.items()},'matched_count_totals':report['matched_count_totals'],'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()

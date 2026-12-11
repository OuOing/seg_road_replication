"""Fit the frozen fourteen-source maps and evaluate once on eleven source roles."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyze_samroad_native_confidence import metric
from bridge_only_pilot import weighted_graph
from fit_functional_oof import read,logit


def features(rows,roleout=False):
    manifest=Path('experiments/results/2026-12-08')/('alignment_roleout' if roleout else 'samroad_fit_cohort')/'summary.json'
    geometry=read('experiments/results/2026-12-08/alignment_roleout/candidates.csv.gz' if roleout else 'experiments/results/2026-12-08/samroad_native_confidence/candidates.csv.gz')
    lookup={(r['source'],int(r['first']),int(r['last'])):r for r in geometry};graphs={}
    for record in json.loads(manifest.read_text())['records']:
        source=record['source'];file=Path(f'runs/alignment_roleout/{source}/baseline.npz' if roleout else f'runs/samroad_fit_cohort/{source}/prediction.npz')
        assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['baseline_sha256' if roleout else 'cache_sha256']
        with np.load(file,allow_pickle=False) as bundle:points=bundle['points_rc']*np.asarray(record['actual_gsd_yx']);edges=bundle['accepted_undirected_edges']
        g=weighted_graph(points,edges);_,comp=connected_components(g,directed=False);size=np.bincount(comp)
        length=np.bincount(comp[edges[:,0]],weights=np.linalg.norm(points[edges[:,0]]-points[edges[:,1]],axis=1),minlength=len(size));graphs[source]=(comp,size,length,g.getnnz(axis=1))
    x=[]
    for r in rows:
        a,b=int(r['first']),int(r['last']);c,s,l,d=graphs[r['source']];local=lookup[(r['source'],a,b)]
        x.append([logit(r['native_path']),logit(r['baseline']),logit(r['matched_geometry']),float(local['endpoint_min']),float(local['straight_mean']),np.log1p(float(r['length_m'])),
            *[np.log1p(v) for v in (*sorted([s[c[a]],s[c[b]]]),*sorted([l[c[a]],l[c[b]]]))],*sorted([d[a],d[b]])])
    return np.asarray(x,dtype=float)


def main():
    start=time.monotonic();root=Path('experiments/results/2026-12-11');out=root/'functional_roleout';out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing functional role-out results')
    train=read(root/'single_bridge/candidates.csv.gz');test=read(root/'single_bridge_roleout/candidates.csv.gz');x=features(train);z=features(test,True)
    prior=json.loads((root/'functional_oof/summary.json').read_text());names=prior['feature_names']
    replay=read(root/'functional_oof/predictions_features.csv.gz');assert np.allclose(x,[[float(r[n]) for n in names] for r in replay],atol=1e-12,rtol=1e-12)
    known=np.asarray([r['observable']=='True' for r in train]);y=np.asarray([int(r['beneficial_strict']) if r['beneficial_strict'] else -1 for r in train])
    observed=np.asarray([r['observable']=='True' for r in test]);truth=np.asarray([int(r['beneficial_strict']) if r['beneficial_strict'] else -1 for r in test]);sources=np.asarray([r['source'] for r in test])
    assert not {r['source'] for r in train}&set(sources)
    predictions={n:np.asarray([float(r[n]) for r in test]) for n in ('baseline','matched_geometry','native_path')};parameters={}
    for name,cols in (('F1_path',[0]),('F2_local',list(range(6))),('F3_graph',list(range(12)))):
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight=None,max_iter=2000,random_state=20261211));model.fit(x[known][:,cols],y[known]);predictions[name]=model.predict_proba(z[:,cols])[:,1]
        scaler,lr=model[0],model[1];parameters[name]={'columns':cols,'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'coefficient':lr.coef_[0].tolist(),'intercept':float(lr.intercept_[0])}
    results={}
    for name,p in predictions.items():
        per={s:metric(truth[(sources==s)&observed],p[(sources==s)&observed]) for s in sorted(set(sources))}
        results[name]={'pooled':metric(truth[observed],p[observed]),'sources':per,'macro':{k:float(np.mean([v[k] for v in per.values() if v[k] is not None])) for k in ('ap','brier','ece10')},
            'sensitivity':{tol:metric(np.asarray([int(test[i]['beneficial_'+tol]) for i in np.flatnonzero(observed)]),p[observed]) for tol in ('tol01','tol05')}}
    groups=[np.flatnonzero((sources==s)&observed) for s in sorted(set(sources))];rng=np.random.default_rng(20261211);deltas={n:{k:[] for k in ('ap','brier')} for n in ('matched_geometry','F2_local')}
    for _ in range(1000):
        if time.monotonic()-start>300:raise TimeoutError('Five-minute role-out budget')
        ids=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);a=metric(truth[ids],predictions['F3_graph'][ids])
        for name,ds in deltas.items():
            b=metric(truth[ids],predictions[name][ids])
            for k in ds:
                if a[k] is not None and b[k] is not None:ds[k].append(a[k]-b[k])
    rows=[{'source':r['source'],'first':r['first'],'last':r['last'],'observable':bool(observed[i]),'label':int(truth[i]) if observed[i] else None,**{n:float(p[i]) for n,p in predictions.items()},**{n:float(v) for n,v in zip(names,z[i])}} for i,r in enumerate(test)]
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'predictions_features.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode('utf-8'),mtime=0));(out/'models_numeric.json').write_text(json.dumps(parameters,indent=2))
    report={'scope':'Frozen functional proxy maps fit on fourteen source roles, evaluated on eleven previously used roles; no independent-geographic or repair-safety claim',
        'all_candidates':len(test),'observed':int(observed.sum()),'unobserved':int((~observed).sum()),'positive':int((truth==1).sum()),'results':results,
        'F3_minus_control':{n:{k:{'mean':float(np.mean(v)),'ci95':np.quantile(v,[.025,.975]).tolist()} for k,v in d.items()} for n,d in deltas.items()},
        'training_feature_replay_passed':True,'wall_seconds':time.monotonic()-start,
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_functional_roleout_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'metrics':{n:r['pooled'] for n,r in results.items()},'differences':report['F3_minus_control'],'observed':report['observed'],'positive':report['positive']}),flush=True)


if __name__=='__main__':main()

"""Fixed functional-event maps with source-held-out, GT-free graph features."""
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


def read(file):
    with gzip.open(file,'rt',newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))


def logit(p):
    p=np.clip(float(p),1e-6,1-1e-6);return float(np.log(p/(1-p)))


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-11/functional_oof');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing functional OOF experiment')
    input_file=Path('experiments/results/2026-12-11/single_bridge/candidates.csv.gz');rows=read(input_file)
    parent=json.loads(Path('experiments/results/2026-12-11/single_bridge/summary.json').read_text());assert parent['functional_learning_gate']
    geometry=read('experiments/results/2026-12-08/samroad_native_confidence/candidates.csv.gz');lookup={(r['source'],int(r['first']),int(r['last'])):r for r in geometry}
    manifest=json.loads(Path('experiments/results/2026-12-08/samroad_fit_cohort/summary.json').read_text());graphs={}
    for record in manifest['records']:
        source=record['source'];file=Path(f'runs/samroad_fit_cohort/{source}/prediction.npz');assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['cache_sha256']
        with np.load(file,allow_pickle=False) as bundle:points=bundle['points_rc']*np.asarray(record['actual_gsd_yx']);edges=bundle['accepted_undirected_edges']
        graph=weighted_graph(points,edges);_,component=connected_components(graph,directed=False);sizes=np.bincount(component)
        lengths=np.bincount(component[edges[:,0]],weights=np.linalg.norm(points[edges[:,0]]-points[edges[:,1]],axis=1),minlength=len(sizes))
        graphs[source]=(component,sizes,lengths,graph.getnnz(axis=1))
    features=[]
    for row in rows:
        a,b=int(row['first']),int(row['last']);local=lookup[(row['source'],a,b)];comp,size,length,degree=graphs[row['source']]
        assert comp[a]!=comp[b] and degree[a]>0 and degree[b]>0
        context=[np.log1p(v) for v in (*sorted([size[comp[a]],size[comp[b]]]),*sorted([length[comp[a]],length[comp[b]]]))]+list(map(float,sorted([degree[a],degree[b]])))
        features.append([logit(row['native_path']),logit(row['baseline']),logit(row['matched_geometry']),float(local['endpoint_min']),float(local['straight_mean']),float(np.log1p(float(row['length_m']))),*context])
    names=['path_logit','base_logit','geometry_logit','endpoint_min','straight_mean','log_length_m','log_component_nodes_min','log_component_nodes_max','log_component_length_min','log_component_length_max','degree_min','degree_max']
    x=np.asarray(features);assert np.isfinite(x).all() and x.shape==(2914,12)
    sources=np.asarray([r['source'] for r in rows]);known=np.asarray([r['observable']=='True' for r in rows]);y=np.asarray([int(r['beneficial_strict']) if r['beneficial_strict'] else -1 for r in rows]);assert known.sum()==1589 and (y==1).sum()==364
    predicted={name:np.asarray([float(r[name]) for r in rows]) for name in ('baseline','matched_geometry','native_path')};folds=[]
    for name,columns in (('F1_path',[0]),('F2_local',list(range(6))),('F3_graph',list(range(12)))):
        p=np.full(len(rows),np.nan)
        for source in sorted(set(sources)):
            if time.monotonic()-start>120:raise TimeoutError('Two-minute functional fitting budget')
            fit=(sources!=source)&known;hold=sources==source;assert len(np.unique(y[fit]))==2
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight=None,max_iter=2000,random_state=20261211))
            model.fit(x[fit][:,columns],y[fit]);p[hold]=model.predict_proba(x[hold][:,columns])[:,1]
            scaler,lr=model[0],model[1]
            numeric=1/(1+np.exp(-(((x[hold][:,columns]-scaler.mean_)/scaler.scale_)@lr.coef_[0]+lr.intercept_[0])))
            assert np.allclose(numeric,p[hold],atol=1e-12,rtol=1e-12)
            folds.append({'model':name,'held_source':source,'columns':columns,'training_observed':int(fit.sum()),'training_positives':int(y[fit].sum()),
                'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),'coefficient':lr.coef_[0].tolist(),'intercept':float(lr.intercept_[0]),'numeric_replay_passed':True})
        assert np.isfinite(p).all();predicted[name]=p
    results={}
    for name,p in predicted.items():
        per={s:metric(y[(sources==s)&known],p[(sources==s)&known]) for s in sorted(set(sources))}
        results[name]={'pooled':metric(y[known],p[known]),'sources':per,'macro':{k:float(np.mean([r[k] for r in per.values() if r[k] is not None])) for k in ('ap','brier','ece10')}}
    group=[np.flatnonzero((sources==s)&known) for s in sorted(set(sources))];rng=np.random.default_rng(20261211);delta={'ap':[],'brier':[]}
    for _ in range(1000):
        if time.monotonic()-start>120:raise TimeoutError('Two-minute functional fitting budget')
        ix=np.concatenate([group[i] for i in rng.integers(0,len(group),len(group))]);a,b=[metric(y[ix],predicted[name][ix]) for name in ('F2_local','F3_graph')]
        for key in delta:
            if a[key] is not None and b[key] is not None:delta[key].append(b[key]-a[key])
    saved=[{'source':r['source'],'first':r['first'],'last':r['last'],'observable':bool(known[i]),'label':int(y[i]) if known[i] else None,
        **{n:float(p[i]) for n,p in predicted.items()},**{name:float(value) for name,value in zip(names,x[i])}} for i,r in enumerate(rows)]
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(saved[0]));writer.writeheader();writer.writerows(saved)
    (out/'predictions_features.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode('utf-8'),mtime=0));(out/'folds_numeric.json').write_text(json.dumps(folds,indent=2))
    report={'scope':'Fourteen previously used development sources, conditional observed functional proxy OOF only; not independent repair confirmation',
        'all_candidates':len(rows),'observed_candidates':int(known.sum()),'unobserved':int((~known).sum()),'positive':int((y==1).sum()),'results':results,
        'paired_frozen_oof_F3_minus_F2':{key:{'mean':float(np.mean(v)),'ci95':np.quantile(v,[.025,.975]).tolist()} for key,v in delta.items()},
        'feature_names':names,'wall_seconds':time.monotonic()-start,'input_sha256':hashlib.sha256(input_file.read_bytes()).hexdigest(),
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_functional_prediction_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'results':{n:r['pooled'] for n,r in results.items()},'F3_minus_F2':report['paired_frozen_oof_F3_minus_F2'],'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()

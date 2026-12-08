"""Source-held-out calibration diagnostics for frozen native graph queries."""
import csv
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.ndimage import map_coordinates
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from clip_reference_graph import clip_reference_graph
from graph_corridor import GraphCorridorReference


def native_queries(cache,scale):
    points=cache['points_rc'];groups={}
    probability=cache['probability'][:,:,1]
    covered=cache.get('covered',np.isfinite(probability))
    ys=np.flatnonzero(covered.any(axis=1));xs=np.flatnonzero(covered.any(axis=0))
    if not len(ys) or not len(xs):raise ValueError('Missing covered rectangle')
    top,left=int(ys[0]),int(xs[0]);bottom,right=int(ys[-1])+1,int(xs[-1])+1
    if not covered[top:bottom,left:right].all():raise ValueError('Coverage is not rectangular')
    road=probability[top:bottom,left:right]
    for edge,score in zip(cache['query_edges'],cache['edge_scores']):
        key=tuple(sorted(map(int,edge)))
        if key[0]==key[1]:raise ValueError('Self query is not a path')
        groups.setdefault(key,[]).append(float(score))
    expected=set(map(tuple,np.asarray(cache['accepted_undirected_edges'],dtype=int)))
    assert {pair for pair,scores in groups.items() if max(scores)>.5}==expected
    for (first,last),scores in sorted(groups.items()):
        endpoints=points[[first,last]];length=float(np.linalg.norm((endpoints[1]-endpoints[0])*scale))
        steps=max(2,int(np.ceil(length))+1);grid=np.linspace(endpoints[0],endpoints[1],steps)
        if np.any(grid<[top,left]) or np.any(grid>[bottom-1,right-1]):raise ValueError('Query leaves covered rectangle')
        # Avoid zero-weight NaN contamination at the uncovered outer border.
        sampled=map_coordinates(road,(grid-[top,left]).T,order=1,mode='nearest')
        if not np.isfinite(sampled).all():raise ValueError('Nonfinite road evidence on an in-coverage query')
        row={'first':first,'last':last,'score_max':max(scores),'score_mean':float(np.mean(scores)),
             'directions':len(scores),'length_m':length,'endpoint_min':float(min(sampled[0],sampled[-1])),
             'straight_mean':float(sampled.mean()),'accepted':max(scores)>.5}
        yield row,grid*scale


def metric(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    if not len(y):return {'n':0,'positive':0,'ap':None,'brier':None,'ece10':None}
    bins=np.minimum((p*10).astype(int),9);ece=0.
    for b in range(10):
        keep=bins==b
        if keep.any():ece+=keep.mean()*abs(y[keep].mean()-p[keep].mean())
    return {'n':len(y),'positive':int(y.sum()),'ap':float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
            'brier':float(np.mean((p-y)**2)),'ece10':float(ece)}


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-08/samroad_native_confidence');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing native confidence experiment')
    frozen=json.loads(Path('experiments/results/2026-12-08/samroad_fit_cohort/summary.json').read_text())
    assert frozen['processed_sources']==14
    rows=[];source_records=[]
    for source_index,record in enumerate(frozen['records']):
        begin=time.monotonic();source=record['source'];file=Path(f'runs/samroad_fit_cohort/{source}/prediction.npz')
        assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['cache_sha256']
        # NpzFile decompresses on each lookup; materialize once per source.
        with np.load(file,allow_pickle=False) as bundle:
            cache={name:bundle[name] for name in bundle.files}
        scale=np.asarray(record['actual_gsd_yx']);gh,gw=record['model_hw']
        original=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text());original['nodes']=(np.array(original['nodes'])*.3).tolist()
        clipped=clip_reference_graph(original,[64*scale[0],64*scale[1],(gh-64)*scale[0],(gw-64)*scale[1]])
        reference=GraphCorridorReference(clipped,scale=1)
        candidates=list(native_queries(cache,scale));full_count=len(candidates)
        if full_count>5000:
            candidates=sorted(candidates,key=lambda item:hashlib.sha256(f'{source}:{item[0]["first"]}:{item[0]["last"]}'.encode()).hexdigest())[:3000]
        current=[]
        for row,path in candidates:
            if time.monotonic()-start>300:raise TimeoutError('Native label five-minute budget')
            row={'source':source,**row}
            strict,relaxed=[reference.evaluate(path,radius=r) for r in (4.,8.)]
            assert not strict['graph_supported_proxy'] or relaxed['graph_supported_proxy']
            for radius,result in ((4,strict),(8,relaxed)):
                for name in ('start_matched','end_matched','global_reachable','geometry_support_fraction','corridor_feasible','graph_supported_proxy'):
                    row[f'{name}_{radius}m']=result[name]
            current.append(row)
        rows.extend(current);accepted=[r for r in current if r['accepted']]
        source_records.append({'source':source,'all_unique_queries':full_count,'labeled_queries':len(current),
             'strict_positive':sum(r['graph_supported_proxy_4m'] for r in current),'relaxed_positive':sum(r['graph_supported_proxy_8m'] for r in current),
             'accepted':len(accepted),'accepted_strict_negative':sum(not r['graph_supported_proxy_4m'] for r in accepted),
             'accepted_relaxed_negative':sum(not r['graph_supported_proxy_8m'] for r in accepted),'seconds':time.monotonic()-begin})
        print(json.dumps(source_records[-1]),flush=True)
        if source_index==2 and any(r['seconds']/max(r['labeled_queries'],1)>.1 for r in source_records):raise RuntimeError('Three-source label expansion gate failed')
    with (out/'candidates.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    sources=np.array([r['source'] for r in rows]);y=np.array([r['graph_supported_proxy_4m'] for r in rows],dtype=int)
    raw=np.array([r['score_max'] for r in rows]);logit=np.log(np.clip(raw,1e-6,1-1e-6)/(1-np.clip(raw,1e-6,1-1e-6)))
    x=np.array([[logit[i],r['endpoint_min'],r['straight_mean'],np.log1p(r['length_m'])] for i,r in enumerate(rows)])
    predictions={'raw_max':raw,'road_mean':np.array([r['straight_mean'] for r in rows]),'platt':np.empty(len(rows)),'geometry':np.empty(len(rows))}
    fold_records=[];model_dir=Path('runs/samroad_native_confidence');model_dir.mkdir(exist_ok=True)
    for name,columns in (('platt',[0]),('geometry',[0,1,2,3])):
        for source in sorted(set(sources)):
            fit=sources!=source;hold=~fit
            if len(np.unique(y[fit]))!=2:raise ValueError('One-class held-source training fold')
            estimator=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight=None,max_iter=2000,random_state=20261208))
            estimator.fit(x[fit][:,columns],y[fit]);predictions[name][hold]=estimator.predict_proba(x[hold][:,columns])[:,1]
            fold_records.append({'model':name,'held_source':source,'training_sources':len(set(sources[fit])),'metrics':metric(y[hold],predictions[name][hold])})
        estimator=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight=None,max_iter=2000,random_state=20261208))
        estimator.fit(x[:,columns],y);joblib.dump(estimator,model_dir/(name+'.joblib'))
    oof=[{'source':r['source'],'first':r['first'],'last':r['last'],'label4':int(y[i]),
          'label8':int(r['graph_supported_proxy_8m']),**{name:float(p[i]) for name,p in predictions.items()}} for i,r in enumerate(rows)]
    with (out/'oof.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(oof[0]));writer.writeheader();writer.writerows(oof)
    rng=np.random.default_rng(20261208);groups=[np.flatnonzero(sources==source) for source in sorted(set(sources))]
    differences={name:{'brier':[],'ap':[]} for name in ('platt','geometry')}
    for _ in range(1000):
        chosen=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);base=metric(y[chosen],raw[chosen])
        for name in differences:
            value=metric(y[chosen],predictions[name][chosen]);differences[name]['brier'].append(value['brier']-base['brier'])
            if value['ap'] is not None and base['ap'] is not None:differences[name]['ap'].append(value['ap']-base['ap'])
    intervals={name:{key:{'mean':float(np.mean(values)),'ci95':np.quantile(values,[.025,.975]).tolist(),'valid_bootstraps':len(values)} for key,values in group.items()} for name,group in differences.items()}
    report={'scope':'Four-meter corridor proxy, source-held-out development diagnostics only; not real-turn calibration or risk guarantee',
            'model_sha256':frozen['model_sha256'],'source_count':len(groups),'candidate_count':len(rows),'sources':source_records,
            'strict_metrics':{name:metric(y,p) for name,p in predictions.items()},
            'relaxed_label_sensitivity':{name:metric([r['graph_supported_proxy_8m'] for r in rows],p) for name,p in predictions.items()},
            'folds':fold_records,'paired_conditional_oof_bootstrap':intervals,'wall_seconds':time.monotonic()-start,
            'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_samroad_native_confidence_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'metrics':report['strict_metrics'],'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()

"""Fixed source-held logistic rankers for a graph-corridor development proxy."""

import csv
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def metrics(labels,scores):
    return {'positive':int(labels.sum()),'total':len(labels),
            'average_precision':float(average_precision_score(labels,scores)) if len(np.unique(labels))==2 else None,
            'brier':float(brier_score_loss(labels,scores)) if len(labels) else None}


def main():
    started=time.monotonic()
    data=Path('experiments/results/2026-12-07/graph_corridor_candidates')
    output=Path('experiments/results/2026-12-07/corridor_rankers')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'summary.json').exists():
        raise FileExistsError('Existing ranker evidence must not be overwritten')
    replay=json.loads((data/'replay.json').read_text())
    assert replay['cached_scores_and_graph_proxy_labels_match']
    with (data/'per_candidate.csv').open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    paths=[json.loads(row) for row in Path('runs/graph_corridor_candidates/paths.jsonl').read_text().splitlines()]
    prep=json.loads(Path('data/wildroad_train/prepared.json').read_text())
    sources=sorted({r['source'] for r in rows})
    source_info={r['source']:r for r in prep['sources']}
    names=['endpoint_min','endpoint_distance_m','straight_mean','local_bottleneck','route_mean','route_length_ratio']
    features=[]
    for row,path in zip(rows,paths):
        assert row['source']==path['source']
        info=source_info[row['source']]
        scale=np.array([info['height']*.3/info['grid_hw'][0],info['width']*.3/info['grid_hw'][1]])
        ends=np.array([path['path_grid_rc'][0],path['path_grid_rc'][-1]])*scale
        distance=float(np.linalg.norm(ends[1]-ends[0]))
        features.append([float(row['endpoint_min']),distance,float(row['straight_mean']),float(row['local_bottleneck']),
                         float(row['route_mean']),float(row['proposed_length_m'])/distance])
    X=np.asarray(features)
    y=np.array([r['graph_supported_proxy']=='True' for r in rows])
    groups=np.array([r['source'] for r in rows])
    disconnected=np.array([r['predicted_connected']=='False' for r in rows])
    configurations={'endpoints':[0,1],'with_straight':[0,1,2],'with_route':list(range(6))}
    predictions={name:np.full(len(y),np.nan) for name in configurations}
    folds=[]
    for held in sources:
        if time.monotonic()-started>300:
            raise TimeoutError('Five-minute CPU budget reached')
        fit,test=groups!=held,groups==held
        train_sources=sorted(set(groups[fit]))
        assert held not in train_sources and fit.sum()+test.sum()==len(y)
        weights=np.array([fit.sum()/(len(train_sources)*np.sum(groups[fit]==g)) for g in groups[fit]])
        for name,columns in configurations.items():
            estimator=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000))
            estimator.fit(X[fit][:,columns],y[fit],logisticregression__sample_weight=weights)
            predictions[name][test]=estimator.predict_proba(X[test][:,columns])[:,1]
        folds.append({'held_source':held,'fit_sources':train_sources,'fit_candidates':int(fit.sum()),'held_candidates':int(test.sum())})
    assert all(np.isfinite(p).all() for p in predictions.values())
    comparisons={name:{'all':metrics(y,p),'predicted_disconnected':metrics(y[disconnected],p[disconnected]),
                       'per_source':{source:metrics(y[groups==source],p[groups==source]) for source in sources}}
                 for name,p in predictions.items()}
    generator=np.random.default_rng(20261207)
    bootstrap=[]
    members=[np.flatnonzero(groups==source) for source in sources]
    for _ in range(500):
        selected=np.concatenate([members[i] for i in generator.integers(len(sources),size=len(sources))])
        if len(np.unique(y[selected]))==2:
            bootstrap.append(float(average_precision_score(y[selected],predictions['with_route'][selected])-
                                   average_precision_score(y[selected],predictions['with_straight'][selected])))
    final={}
    run=Path('runs/corridor_rankers')
    run.mkdir(exist_ok=True)
    weights=np.array([len(y)/(len(sources)*np.sum(groups==g)) for g in groups])
    for name,columns in configurations.items():
        estimator=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000))
        estimator.fit(X[:,columns],y,logisticregression__sample_weight=weights)
        joblib.dump(estimator,run/(name+'.joblib'))
        scale=estimator.named_steps['standardscaler']
        clf=estimator.named_steps['logisticregression']
        final[name]={'features':[names[i] for i in columns],'mean':scale.mean_.tolist(),'scale':scale.scale_.tolist(),
                     'coefficient':clf.coef_[0].tolist(),'intercept':float(clf.intercept_[0])}
    with (output/'oof_predictions.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['source','row_index','label','predicted_disconnected',*configurations])
        writer.writeheader()
        writer.writerows({'source':r['source'],'row_index':i,'label':int(y[i]),'predicted_disconnected':int(disconnected[i]),
                          **{name:float(p[i]) for name,p in predictions.items()}} for i,r in enumerate(rows))
    summary={'scope':'Post-hoc source-held cross-fitting inside connection-fit development sources; proxy target only',
             'sources':len(sources),'candidate_count':len(y),'features':names,'results':comparisons,'folds':folds,
             'route_minus_straight_AP_interval_95_fixed_oof_source_bootstrap':np.quantile(bootstrap,[.025,.975]).tolist(),
             'bootstrap_valid_repeats':len(bootstrap),'final_models':final,'calibration_sources_accessed':False,
             'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-07_corridor_ranker_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
             'wall_seconds':time.monotonic()-started}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({'results':{k:{n:v[n] for n in ('all','predicted_disconnected')} for k,v in comparisons.items()},
                      'interval':summary['route_minus_straight_AP_interval_95_fixed_oof_source_bootstrap'],'seconds':time.monotonic()-started}),flush=True)


if __name__=='__main__':
    main()

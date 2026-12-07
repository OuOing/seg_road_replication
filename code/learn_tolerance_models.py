"""Source-held exploration and final frozen fit, before calibration access."""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import time

import joblib
import numpy as np
from sklearn.metrics import average_precision_score,brier_score_loss

from tolerance_candidates import FEATURES
from tolerance_models import fit_model,model_scores


def evaluate(y,score):
    return {'positive':int(y.sum()),'total':len(y),'AP':float(average_precision_score(y,score)) if len(np.unique(y))==2 else None,
            'brier':float(brier_score_loss(y,score))}


def main():
    started=time.monotonic()
    base=Path('experiments/results/2026-12-07')
    data=base/'tolerance_fit'
    summary=json.loads((data/'summary.json').read_text())
    assert summary['complete'] and summary['candidate_count']==2636
    with (data/'per_candidate.csv').open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    X=np.array([[float(r[f]) for f in FEATURES] for r in rows])
    states=np.array([int(r['state']) for r in rows]);groups=np.array([r['source'] for r in rows])
    y4,y8=states==2,states!=0
    with (base/'corridor_rankers/oof_predictions.csv').open(newline='',encoding='utf-8') as stream:
        old=list(csv.DictReader(stream))
    assert len(old)==len(rows) and all(a['source']==b['source'] for a,b in zip(rows,old))
    names=('stable_only','ternary_straight','ternary_route')
    scores={name:np.full(len(rows),np.nan) for name in ('strict_binary',*names)}
    scores['strict_binary']=np.array([float(r['with_route']) for r in old])
    upper={name:np.full(len(rows),np.nan) for name in names if name.startswith('ternary')}
    middle={name:np.full(len(rows),np.nan) for name in upper}
    folds=[]
    for source in summary['sources']:
        if time.monotonic()-started>300:
            raise TimeoutError('Five-minute model learning budget reached')
        fit,test=groups!=source,groups==source
        assert source not in set(groups[fit])
        for name in names:
            model,columns=fit_model(X[fit],states[fit],groups[fit],name)
            lower,hi,amb=model_scores(model,X[test],columns,name.startswith('ternary'))
            scores[name][test]=lower
            if hi is not None:
                upper[name][test]=hi;middle[name][test]=amb
        folds.append({'held_source':source,'fit_sources':sorted(set(groups[fit]))})
    results={}
    disconnected=np.array([r['predicted_connected']=='0' for r in rows])
    for name,prediction in scores.items():
        assert np.isfinite(prediction).all()
        results[name]={'strict':evaluate(y4,prediction),'lenient_same_score':evaluate(y8,prediction),
                       'strict_predicted_disconnected':evaluate(y4[disconnected],prediction[disconnected])}
        if name in upper:
            results[name]['lenient_own_score']=evaluate(y8,upper[name])
            results[name]['tolerance_sensitive_AP']=float(average_precision_score(states==1,middle[name]))
    output=base/'tolerance_models';output.mkdir(exist_ok=True)
    if (output/'summary.json').exists():
        raise FileExistsError('Existing frozen models must not be overwritten')
    run=Path('runs/tolerance_models');run.mkdir(exist_ok=True)
    manifest={}
    shutil.copyfile('runs/corridor_rankers/with_route.joblib',run/'strict_binary.joblib')
    for name in ('strict_binary',*names):
        if name=='strict_binary':
            model,columns=joblib.load(run/(name+'.joblib')),list(range(6))
        else:
            model,columns=fit_model(X,states,groups,name)
            joblib.dump(model,run/(name+'.joblib'))
        scaler,clf=model.named_steps['standardscaler'],model.named_steps['logisticregression']
        manifest[name]={'path':(run/(name+'.joblib')).as_posix(),'sha256':hashlib.sha256((run/(name+'.joblib')).read_bytes()).hexdigest(),
                        'columns':columns,'ternary':name.startswith('ternary'),'classes':clf.classes_.tolist(),
                        'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'coefficient':clf.coef_.tolist(),'intercept':clf.intercept_.tolist()}
    with (output/'oof_predictions.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['source','row_index','state','lower_label','upper_label',*scores])
        writer.writeheader();writer.writerows({'source':r['source'],'row_index':i,'state':int(states[i]),'lower_label':int(y4[i]),'upper_label':int(y8[i]),
                                              **{name:float(p[i]) for name,p in scores.items()}} for i,r in enumerate(rows))
    result={'scope':'Exploratory source-held fitting cohort; scores are not calibrated probability intervals',
            'sources':summary['sources'],'candidate_count':len(rows),'state_counts':summary['state_counts'],'features':FEATURES,
            'primary_model':'ternary_route','results':results,'folds':folds,'models':manifest,'calibration_accessed':False,
            'fit_data_sha256':hashlib.sha256((data/'per_candidate.csv').read_bytes()).hexdigest(),
            'plan_sha256_lf':summary['plan_sha256_lf'],'wall_seconds':time.monotonic()-started}
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'results':results,'states':summary['state_counts'],'seconds':time.monotonic()-started}),flush=True)


if __name__=='__main__':
    main()

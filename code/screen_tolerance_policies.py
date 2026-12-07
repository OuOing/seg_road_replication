"""Freeze source-level proxy thresholds, then apply them without refitting."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

from source_risk_screen import calibrate,loss_bounds
from tolerance_candidates import FEATURES
from tolerance_models import model_scores


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',choices=('calibration','development'),required=True)
    args=parser.parse_args()
    base=Path('experiments/results/2026-12-07')
    model_file=base/'tolerance_models/summary.json'
    manifest=json.loads(model_file.read_text())
    data=base/('tolerance_'+args.cohort)
    summary=json.loads((data/'summary.json').read_text())
    assert summary['complete'] and not set(summary['sources']) & set(manifest['sources'])
    with (data/'per_candidate.csv').open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    X=np.array([[float(r[f]) for f in FEATURES] for r in rows])
    y4=np.array([int(r['lower_label']) for r in rows]);y8=np.array([int(r['upper_label']) for r in rows])
    groups=np.array([r['source'] for r in rows])
    eligible=np.array([r['predicted_connected']=='0' for r in rows])
    result={}
    output=base/('tolerance_'+args.cohort+'_screen')
    output.mkdir(exist_ok=True)
    if (output/'summary.json').exists():
        raise FileExistsError('Existing policy evidence must not be overwritten')
    frozen=None
    if args.cohort=='development':
        frozen=json.loads((base/'tolerance_calibration_screen/summary.json').read_text())
        assert frozen['model_manifest_sha256']==hashlib.sha256(model_file.read_bytes()).hexdigest()
    scores={}
    for name,info in manifest['models'].items():
        file=Path(info['path'])
        assert hashlib.sha256(file.read_bytes()).hexdigest()==info['sha256']
        estimator=joblib.load(file)
        score,_,_=model_scores(estimator,X,info['columns'],info['ternary'])
        scores[name]=score
        if args.cohort=='calibration':
            result[name]=calibrate(score[eligible],y4[eligible],y8[eligible],groups[eligible],summary['sources'])
        else:
            threshold=frozen['results'][name]['selected']['threshold']
            result[name]={'frozen_threshold':threshold,'evaluation':loss_bounds(score[eligible],y4[eligible],y8[eligible],groups[eligible],summary['sources'],threshold),
                          'strict_AP':float(average_precision_score(y4[eligible],score[eligible])) if len(np.unique(y4[eligible]))==2 else None,
                          'lenient_AP':float(average_precision_score(y8[eligible],score[eligible])) if len(np.unique(y8[eligible]))==2 else None}
    with (output/'candidate_scores.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['row_index','source','eligible',*scores])
        writer.writeheader();writer.writerows({'row_index':i,'source':r['source'],'eligible':int(eligible[i]),**{name:float(s[i]) for name,s in scores.items()}} for i,r in enumerate(rows))
    report={'cohort':args.cohort,'scope':'Proxy-based development screening only; no exchangeability or real-world-risk claim',
            'primary_model':manifest['primary_model'],'sources':summary['sources'],'candidate_count':len(rows),'eligible_count':int(eligible.sum()),
            'model_manifest_sha256':hashlib.sha256(model_file.read_bytes()).hexdigest(),'cohort_csv_sha256':hashlib.sha256((data/'per_candidate.csv').read_bytes()).hexdigest(),
            'results':result,'risk_guarantee_claimed':False}
    (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'cohort':args.cohort,'eligible':int(eligible.sum()),'results':{name:(r['selected'] if 'selected' in r else r['evaluation']) for name,r in result.items()}}),flush=True)


if __name__=='__main__':
    main()

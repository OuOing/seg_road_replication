"""Fit fixed calibration baselines on the same native-query training corpus."""
import csv
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyze_samroad_native_confidence import native_queries,metric
from samroad_inference_adapter import load_author_model


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-08/matched_calibration');out.mkdir(parents=True,exist_ok=True)
    run=Path('runs/matched_calibration');run.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing matched calibration baseline')
    alignment=json.loads(Path('experiments/results/2026-12-08/target_alignment/summary.json').read_text())
    corpus=json.loads(Path('experiments/results/2026-12-08/target_alignment/corpus.json').read_text())
    records=[r for r in corpus['records'] if (r['role']=='backbone_fit' and r['common_train_eligible']) or (r['role']=='backbone_select' and r['native_selection_eligible'])]
    torch.set_num_threads(2);model,config,_=load_author_model('runs/vendor/sam_road')
    file=Path('runs/samroad_domain_decoder/best.pt');assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==alignment['protocol']['base_checkpoint_sha256']
    model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['state_dict'],strict=True);model.eval().to('cuda')
    rows=[]
    for index,record in enumerate(records):
        if time.monotonic()-start>300:raise TimeoutError('Five-minute matched calibration budget')
        file=Path('runs/target_alignment/corpus')/(record['stem']+'.npz')
        assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['corpus_sha256']
        with np.load(file,allow_pickle=False) as bundle:a={key:bundle[key] for key in bundle.files}
        features=torch.from_numpy(np.load(Path('runs/samroad_domain_decoder/embeddings')/(record['stem']+'.npy'),allow_pickle=False)).to('cuda',memory_format=torch.channels_last)
        with torch.no_grad():
            pts=torch.tensor(a['native_points'][None],device='cuda');pairs=torch.tensor(a['native_pairs'][None],device='cuda');valid=torch.tensor(a['native_valid'][None],device='cuda')
            score=model.infer_toponet(features,pts,pairs,valid)[0,:,:,0].cpu().numpy()
            probability=torch.sigmoid(model.map_decoder(features))[0].permute(1,2,0).cpu().numpy()
        labels={};groups={}
        for edge,label,p in zip(a['native_pairs'][a['native_valid']],a['native_path'][a['native_valid']],score[a['native_valid']]):
            key=tuple(sorted(map(int,edge)))
            if key in labels:assert labels[key]==float(label)
            labels[key]=float(label);groups[key]=max(groups.get(key,0.),float(p))
        cache={'points_rc':a['native_points'][:,::-1],'query_edges':a['native_pairs'][a['native_valid']],
               'edge_scores':score[a['native_valid']],'accepted_undirected_edges':np.array([key for key,p in groups.items() if p>.5],dtype=int).reshape(-1,2),
               'probability':probability,'covered':np.ones((512,512),dtype=bool)}
        for row,_ in native_queries(cache,np.asarray(record['actual_gsd_yx'])):
            row.update(source=record['source'],role=record['role'],stem=record['stem'],label=labels[(row['first'],row['last'])]);rows.append(row)
        if (index+1)%64==0:print(json.dumps({'patches':index+1,'queries':len(rows),'seconds':time.monotonic()-start}),flush=True)
    y=np.array([r['label'] for r in rows],dtype=int);raw=np.array([r['score_max'] for r in rows]);sources=np.array([r['source'] for r in rows])
    fit=np.array([r['role']=='backbone_fit' for r in rows]);hold=~fit
    z=np.clip(raw,1e-6,1-1e-6);x=np.array([[np.log(z[i]/(1-z[i])),r['endpoint_min'],r['straight_mean'],np.log1p(r['length_m'])] for i,r in enumerate(rows)])
    def macro(p):
        groups={source:metric(y[(sources==source)&hold],p[(sources==source)&hold]) for source in sorted(set(sources[hold]))}
        return {'sources':groups,'macro_brier':float(np.mean([m['brier'] for m in groups.values()])),
                'macro_ap':float(np.mean([m['ap'] for m in groups.values() if m['ap'] is not None]))}
    baseline=macro(raw);assert abs(baseline['macro_brier']-alignment['initial_selection']['gt_bfs']['macro_brier'])<1e-6
    results={'baseline':baseline};numeric={}
    for name,columns in (('matched_platt',[0]),('matched_geometry',[0,1,2,3])):
        estimator=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight=None,max_iter=2000,random_state=20261208))
        estimator.fit(x[fit][:,columns],y[fit]);probability=estimator.predict_proba(x[:,columns])[:,1];results[name]=macro(probability)
        joblib.dump(estimator,run/(name+'.joblib'))
        scaler=estimator[0];lr=estimator[1]
        numeric[name]={'columns':columns,'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),
                       'coefficient':lr.coef_.tolist(),'intercept':lr.intercept_.tolist(),'classes':lr.classes_.tolist()}
    with (run/'features.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'models_numeric.json').write_text(json.dumps(numeric,indent=2))
    report={'scope':'Same 61-source common native-query training corpus; nine-source development selection only',
            'fit_queries':int(fit.sum()),'selection_queries':int(hold.sum()),'fit_sources':len(set(sources[fit])),
            'selection_sources':len(set(sources[hold])),'common_fit_patches':sum(r['role']=='backbone_fit' for r in records),
            'baseline_replay_passed':True,'selection':results,'wall_seconds':time.monotonic()-start,
            'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_matched_calibration_baseline_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'selection':results,'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()

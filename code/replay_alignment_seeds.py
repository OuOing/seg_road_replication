"""Score all predeclared optimizer seeds on the same frozen native contexts."""
from collections import defaultdict
import copy
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import scipy
from scipy.sparse.csgraph import connected_components
import torch

from analyze_samroad_native_confidence import metric
from audit_policy_conditioning import structural_change
from bridge_only_pilot import weighted_graph
from finetune_samroad_domain import signature
from samroad_domain_data import dependency_paths
from samroad_inference_adapter import load_author_model,rectangular_patch_info


def read(file):
    with gzip.open(file,'rt',newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-08/seed_native_replay');out.mkdir(parents=True,exist_ok=True)
    run=Path('runs/seed_native_replay');run.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing three-seed native evidence')
    replication=json.loads(Path('experiments/results/2026-12-08/optimization_replication/summary.json').read_text());assert replication['all_two_epochs_completed']
    original=json.loads(Path('experiments/results/2026-12-08/target_alignment/summary.json').read_text())
    dependency_paths();import rtree
    torch.set_num_threads(2);model,_,_=load_author_model('runs/vendor/sam_road');base=Path('runs/samroad_domain_decoder/best.pt')
    assert hashlib.file_digest(base.open('rb'),'sha256').hexdigest()==original['protocol']['base_checkpoint_sha256']
    model.load_state_dict(torch.load(base,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    assert signature(model.image_encoder)==original['protocol']['encoder_sha256'] and signature(model.map_decoder)==original['protocol']['map_decoder_sha256']
    heads={'baseline':model.topo_net};head_hashes={}
    for seed in (20261208,20261209,20261210):
        folder=Path('runs/target_alignment') if seed==20261208 else Path(f'runs/optimization_replication/{seed}')
        manifest=original if seed==20261208 else json.loads(Path(f'experiments/results/2026-12-08/optimization_replication/{seed}/summary.json').read_text())
        file=folder/'native_path_best.pt';sha=hashlib.file_digest(file.open('rb'),'sha256').hexdigest();assert sha==manifest['head_sha256']['native_path']
        assert manifest['protocol']['encoder_sha256']==original['protocol']['encoder_sha256'] and manifest['protocol']['map_decoder_sha256']==original['protocol']['map_decoder_sha256']
        head=copy.deepcopy(model.topo_net);head.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['topo_state_dict'],strict=True)
        heads[str(seed)]=head;head_hashes[str(seed)]=sha
    model.eval().to('cuda')
    for head in heads.values():head.eval().to('cuda')
    cohorts={'development14':json.loads(Path('experiments/results/2026-12-08/samroad_fit_cohort/summary.json').read_text())['records'],
             'roleout11':json.loads(Path('experiments/results/2026-12-08/alignment_roleout/summary.json').read_text())['records']}
    previous=json.loads((out/'progress.json').read_text())['records'] if (out/'progress.json').exists() else []
    resumed_records={(r['cohort'],r['source']):r for r in previous}
    records=[];all_scores={};total_bytes=0;structural={};bridge_keys={}
    for cohort,source_records in cohorts.items():
        for record in source_records:
            begin=time.monotonic();source=record['source'];prefix=Path(f'runs/samroad_fit_cohort/{source}') if cohort=='development14' else Path(f'runs/alignment_roleout/{source}')
            file=prefix/('prediction.npz' if cohort=='development14' else 'baseline.npz');expected_sha=record['cache_sha256'] if cohort=='development14' else record['baseline_sha256']
            assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==expected_sha
            with np.load(file,allow_pickle=False) as bundle:
                points=bundle['points_rc'][:,::-1].copy();old_edges=bundle['query_edges'];old_scores=bundle['edge_scores'];base_edges=bundle['accepted_undirected_edges']
            c0_file=Path(f'runs/target_alignment_native/{source}.npz') if cohort=='development14' else prefix/'alternate.npz'
            with np.load(c0_file,allow_pickle=False) as bundle:c0_lookup={tuple(map(int,e)):float(p) for e,p in zip(bundle['query_edges'],bundle['edge_scores'])}
            image_file=Path(f'data/wildroad_train/raw/{source}.jpg');assert hashlib.file_digest(image_file.open('rb'),'sha256').hexdigest()==record['image_sha256']
            gh,gw=record['model_hw'];image=np.array(Image.open(image_file).convert('RGB').resize((gw,gh),Image.Resampling.BILINEAR))
            prior=resumed_records.get((cohort,source));resumed=prior is not None
            if resumed:
                saved=run/(source+'.npz')
                assert hashlib.file_digest(saved.open('rb'),'sha256').hexdigest()==prior['cache_sha256']
                with np.load(saved,allow_pickle=False) as bundle:
                    keys=bundle['query_edges'];arrays={name:bundle[name] for name in heads}
                lookup={tuple(map(int,e)):float(p) for e,p in zip(old_edges,old_scores)}
                assert np.array_equal(keys,np.asarray(list(lookup),dtype=int)) and set(lookup)==set(c0_lookup)
                assert all(np.isfinite(a).all() and len(a)==len(keys) for a in arrays.values())
            else:
                tree=rtree.index.Index()
                for i,(x,y) in enumerate(points):tree.insert(i,(x,y,x,y))
                sums={name:defaultdict(float) for name in heads};counts=defaultdict(float)
                for _,(x0,y0),(x1,y1) in rectangular_patch_info(0,(gh,gw),64,512,16):
                    if time.monotonic()-start>900 or time.monotonic()-begin>120:raise TimeoutError('Declared frozen seed replay budget')
                    indices=list(tree.intersection((x0,y0,x1,y1)));n=len(indices)
                    if not n:continue
                    local=points[indices]-np.asarray([x0,y0],dtype=points.dtype)
                    _,neighbors=scipy.spatial.KDTree(local).query(local,k=17,distance_upper_bound=64);neighbors=neighbors[:,1:]
                    src=np.tile(np.arange(n)[:,None],(1,16));valid=neighbors<n
                    if not valid.any():continue
                    pairs=np.stack([src,np.where(valid,neighbors,src)],axis=-1)
                    with torch.no_grad():
                        rgb=torch.tensor(image[None,y0:y1,x0:x1],dtype=torch.float32,device='cuda');features=model.image_encoder((rgb.permute(0,3,1,2)-model.pixel_mean)/model.pixel_std)
                        pts=torch.tensor(local[None],device='cuda');q=torch.tensor(pairs[None],device='cuda');v=torch.tensor(valid[None],device='cuda');sampled=model.bilinear_sampler(features,pts)
                        values={name:head(pts,sampled,q,v)[1][0,:,:,0].cpu().numpy() for name,head in heads.items()}
                    assert all(np.isfinite(value[valid]).all() for value in values.values())
                    for i,j in np.argwhere(valid):
                        a,b=pairs[i,j];key=(indices[a],indices[b]);counts[key]+=1.
                        for name in heads:sums[name][key]+=values[name][i,j]
                lookup={tuple(map(int,e)):float(p) for e,p in zip(old_edges,old_scores)};assert set(lookup)==set(counts)==set(c0_lookup)
                arrays={name:np.asarray([sums[name][key]/counts[key] for key in lookup]) for name in heads};keys=np.asarray(list(lookup),dtype=int)
            errors={}
            for name,expected in (('baseline',np.asarray(list(lookup.values()))),('20261208',np.asarray([c0_lookup[key] for key in lookup]))):
                errors[name]=float(np.max(np.abs(arrays[name]-expected))) if len(expected) else 0.;assert np.allclose(arrays[name],expected,atol=1e-6,rtol=1e-5)
            file=run/(source+'.npz')
            if not resumed:np.savez_compressed(file,query_edges=keys,**arrays)
            total_bytes+=file.stat().st_size
            if total_bytes>100_000_000:raise ValueError('One hundred MB score cache cap exceeded')
            grouped={name:{} for name in heads}
            for index,(a,b) in enumerate(keys):
                key=tuple(sorted((int(a),int(b))))
                for name in heads:grouped[name][key]=max(grouped[name].get(key,0.),float(arrays[name][index]))
            all_scores[source]=grouped
            graph=weighted_graph(points[:,::-1]*np.asarray(record['actual_gsd_yx']),base_edges);_,component=connected_components(graph,directed=False);incident=graph.getnnz(axis=1)>0
            bridge_keys[source]={key for key in grouped['baseline'] if component[key[0]]!=component[key[1]] and incident[key[0]] and incident[key[1]] and grouped['baseline'][key]<=.5}
            structural[source]={}
            for seed in (20261208,20261209,20261210):
                ranked=sorted(grouped[str(seed)],key=lambda k:(-grouped[str(seed)][k],*k))[:len(base_edges)]
                structural[source][str(seed)]=structural_change(len(points),base_edges,ranked)
            item={'cohort':cohort,'source':source,'directed_queries':len(keys),'replay_max_errors':errors,'seconds':prior['seconds'] if resumed else time.monotonic()-begin,'resumed_verified':resumed,'cache_sha256':hashlib.file_digest(file.open('rb'),'sha256').hexdigest()}
            records.append(item);(out/'progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps(item),flush=True)
    assert len(records)==25
    reports={}
    for cohort in cohorts:
        folder='alignment_comparison' if cohort=='development14' else 'alignment_roleout_comparison'
        candidates=Path(f'experiments/results/2026-12-08/{folder}/predictions.csv.gz');rows=read(candidates);sources=np.asarray([r['source'] for r in rows]);y=np.asarray([int(r['label4']) for r in rows]);y8=np.asarray([int(r['label8']) for r in rows])
        groups={s:np.flatnonzero(sources==s) for s in sorted(set(sources))};models={};saved=[]
        bridge=np.asarray([(int(r['first']),int(r['last'])) in bridge_keys[r['source']] for r in rows])
        for seed in (20261208,20261209,20261210):
            p=np.asarray([all_scores[r['source']][str(seed)][(int(r['first']),int(r['last']))] for r in rows])
            if seed==20261208:assert np.allclose(p,np.asarray([float(r['native_path']) for r in rows]),atol=1e-6,rtol=1e-5)
            per={s:metric(y[i],p[i]) for s,i in groups.items()};models[str(seed)]={'strict':metric(y,p),'relaxed':metric(y8,p),
                'macro':{k:float(np.mean([v[k] for v in per.values() if v[k] is not None])) for k in ('ap','brier','ece10')},'sources':per,
                'accepted_05':int((p>.5).sum()),'accepted_strict_positive':int(((p>.5)&(y==1)).sum()),'bridge_conditional':metric(y[bridge],p[bridge]),
                'same_k_structure':{field:sum(structural[s][str(seed)][field] for s in groups) for field in next(iter(structural.values()))[str(seed)]}}
            for i,r in enumerate(rows):
                if seed==20261208:saved.append({**r,'20261208':float(p[i])})
                else:saved[i][str(seed)]=float(p[i])
        stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(saved[0]));writer.writeheader();writer.writerows(saved)
        (out/(cohort+'_predictions.csv.gz')).write_bytes(gzip.compress(stream.getvalue().encode('utf-8'),mtime=0))
        reports[cohort]={'models':models,'three_seed_summary':{key:{'mean':float(np.mean([r['strict'][key] for r in models.values()])),
            'min':float(min(r['strict'][key] for r in models.values())),'max':float(max(r['strict'][key] for r in models.values()))} for key in ('ap','brier')},'parent_predictions_sha256':hashlib.sha256(candidates.read_bytes()).hexdigest()}
    report={'scope':'Fixed-corpus optimizer variability on already viewed sources; no best-seed selection or independent-test claim',
        'records':records,'cohorts':reports,'head_sha256':head_hashes,'cache_bytes':total_bytes,'wall_seconds':time.monotonic()-start,
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_seed_native_replay_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'summary':{name:r['three_seed_summary'] for name,r in reports.items()},'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()

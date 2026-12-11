"""Matched three-head pilot with frozen image features and node generation."""
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from analyze_samroad_native_confidence import metric
from finetune_samroad_domain import signature
from samroad_inference_adapter import load_author_model
from target_alignment_data import prepare_corpus


NAMES=('gt_bfs','gt_path','native_path')


def proposal_metrics(pairs,valid,labels,scores):
    groups={}
    for pair,label,score in zip(pairs[valid],labels[valid],scores[valid]):
        key=tuple(sorted(map(int,pair)))
        if key in groups:
            assert groups[key][0]==float(label)
            groups[key]=(float(label),max(groups[key][1],float(score)))
        else:groups[key]=(float(label),float(score))
    return np.array([r[0] for r in groups.values()]),np.array([r[1] for r in groups.values()])


def main(*,seed=20261208,reuse_corpus=False,run_root=None,out_root=None,budget_seconds=1200,
         plan_file='experiments/2026-12-08_target_alignment_pilot_plan.md'):
    started=time.monotonic();deadline=started+budget_seconds
    os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
    torch.set_num_threads(2);torch.manual_seed(seed)
    out=Path(out_root or 'experiments/results/2026-12-08/target_alignment');run=Path(run_root or 'runs/target_alignment')
    out.mkdir(parents=True,exist_ok=True);run.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists() or (run/'gt_bfs_best.pt').exists():raise FileExistsError('Target-alignment evidence exists')
    def budget():
        if time.monotonic()>deadline:raise TimeoutError('Declared target-alignment execution budget')
    initial=json.loads(Path('experiments/results/2026-12-08/samroad_domain_decoder/summary.json').read_text())
    base=Path('runs/samroad_domain_decoder/best.pt')
    assert hashlib.file_digest(base.open('rb'),'sha256').hexdigest()==initial['best_checkpoint_sha256']
    model,config,_=load_author_model('runs/vendor/sam_road')
    model.load_state_dict(torch.load(base,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    for parameter in model.parameters():parameter.requires_grad=False
    model.eval().to('cuda');encoder_before=signature(model.image_encoder);decoder_before=signature(model.map_decoder)
    heads={name:copy.deepcopy(model.topo_net).to('cuda') for name in NAMES}
    assert len({signature(head) for head in heads.values()})==1
    for head in heads.values():
        for parameter in head.parameters():parameter.requires_grad=True
    protocol={'base_checkpoint_sha256':initial['best_checkpoint_sha256'],'seed':seed,'heads':list(NAMES),
              'max_epochs':2,'learning_rate':1e-4,'weight_decay':.01,'batch_size':1,'gradient_clip_norm':1.,
              'encoder_sha256':encoder_before,'map_decoder_sha256':decoder_before,'budget_seconds':budget_seconds,
              'fit_sources':61,'selection_sources':9,'selection_event':'Four-meter corridor on all unique native proposals, source macro',
              'plan_sha256_lf':hashlib.sha256(Path(plan_file).read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    if reuse_corpus:
        manifest=Path('experiments/results/2026-12-08/target_alignment/corpus.json')
        records=json.loads(manifest.read_text())['records'];corpus_folder=Path('runs/target_alignment/corpus')
        for record in records:
            budget();file=corpus_folder/(record['stem']+'.npz')
            assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['corpus_sha256']
        embeddings=json.loads(Path('experiments/results/2026-12-08/samroad_domain_decoder/embeddings.json').read_text())['records']
        for record in embeddings:
            budget();file=Path('runs/samroad_domain_decoder/embeddings')/(record['stem']+'.npy')
            assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==record['embedding_sha256']
        protocol.update(corpus_seed=20261208,shared_frozen_corpus=True,corpus_manifest_sha256=hashlib.sha256(manifest.read_bytes().replace(b'\r\n',b'\n')).hexdigest())
        (out/'corpus_reference.json').write_text(json.dumps({'manifest':str(manifest),'sha256_lf':protocol['corpus_manifest_sha256'],'records':len(records),'all_hashes_verified':True},indent=2))
    else:
        records=prepare_corpus(model,config,run,out,budget);corpus_folder=run/'corpus'
    train=[r for r in records if r['role']=='backbone_fit' and r['common_train_eligible']]
    selection=[r for r in records if r['role']=='backbone_select' and r['native_selection_eligible']]
    select_sources=sorted({r['source'] for r in records if r['role']=='backbone_select'})
    if len({r['source'] for r in train})<50:raise ValueError('Insufficient common training sources')
    protocol.update(common_training_patches=len(train),all_training_patches=488,native_selection_patches=len(selection),all_selection_patches=72)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(json.dumps({'corpus_complete':True,'train_patches':len(train),'selection_patches':len(selection),'seconds':time.monotonic()-started}),flush=True)
    embedding_root=Path('runs/samroad_domain_decoder/embeddings')
    def tensors(record,kind,training):
        with np.load(corpus_folder/(record['stem']+'.npz'),allow_pickle=False) as bundle:
            arrays={name:bundle[name] for name in bundle.files}
        prefix='native' if kind=='native_path' else 'gt'
        rows=arrays['native_train_rows'] if training and prefix=='native' else slice(None)
        points=torch.tensor(arrays[prefix+'_points'][None],dtype=torch.float32,device='cuda')
        pairs_np=arrays[prefix+'_pairs'][rows];valid_np=arrays[prefix+'_valid'][rows]
        label_key='gt_bfs' if kind=='gt_bfs' else prefix+'_path';labels_np=arrays[label_key][rows]
        pairs=torch.tensor(pairs_np[None],dtype=torch.long,device='cuda');valid=torch.tensor(valid_np[None],dtype=torch.bool,device='cuda')
        labels=torch.tensor(labels_np[None],dtype=torch.float32,device='cuda')
        return points,pairs,valid,labels,arrays
    def features(record):
        return torch.from_numpy(np.load(embedding_root/(record['stem']+'.npy'),allow_pickle=False)).to('cuda',memory_format=torch.channels_last)
    def evaluate(epoch):
        for head in heads.values():head.eval()
        by_source={name:{source:[[],[]] for source in select_sources} for name in NAMES}
        saved={'labels':[],'sources':[],**{name:[] for name in NAMES}}
        for record in selection:
            budget();points,pairs,valid,labels,arrays=tensors(record,'native_path',False)
            with torch.no_grad():
                sampled=model.bilinear_sampler(features(record),points)
                for name,head in heads.items():
                    logits,_=head(points,sampled,pairs,valid);score=torch.sigmoid(logits[0,:,:,0]).cpu().numpy()
                    y,p=proposal_metrics(arrays['native_pairs'],arrays['native_valid'],arrays['native_path'],score)
                    by_source[name][record['source']][0].extend(y.tolist());by_source[name][record['source']][1].extend(p.tolist())
                    saved[name].extend(p.tolist())
                    if name==NAMES[0]:saved['labels'].extend(y.tolist());saved['sources'].extend([record['source']]*len(y))
        output={}
        for name,groups in by_source.items():
            per_source={source:metric(*values) for source,values in groups.items()}
            briers=[r['brier'] for r in per_source.values() if r['brier'] is not None];aps=[r['ap'] for r in per_source.values() if r['ap'] is not None]
            output[name]={'sources':per_source,'macro_brier':float(np.mean(briers)) if briers else None,
                          'macro_ap':float(np.mean(aps)) if aps else None,'defined_brier_sources':len(briers),'defined_ap_sources':len(aps)}
        np.savez_compressed(run/f'selection_epoch{epoch}.npz',**{key:np.asarray(value) for key,value in saved.items()})
        return output
    def save(name,epoch,selection,partial=False):
        target=run/(name+('_partial.pt' if partial else '_best.pt'));temporary=target.with_suffix('.part')
        torch.save({'topo_state_dict':heads[name].state_dict(),'base_checkpoint_sha256':initial['best_checkpoint_sha256'],
                    'head':name,'epoch':epoch,'selection':selection,'protocol':protocol},temporary);temporary.replace(target)
    baseline=evaluate(0)
    assert all(abs(baseline[name]['macro_brier']-baseline[NAMES[0]]['macro_brier'])<1e-7 for name in NAMES)
    if reuse_corpus:
        original=json.loads(Path('experiments/results/2026-12-08/target_alignment/summary.json').read_text())['initial_selection']
        assert all(abs(baseline[name][key]-original[name][key])<1e-7 for name in NAMES for key in ('macro_ap','macro_brier'))
    best=copy.deepcopy(baseline);best_epochs={name:0 for name in NAMES}
    for name in NAMES:save(name,0,baseline[name])
    print(json.dumps({'initial_selection':baseline,'seconds':time.monotonic()-started}),flush=True)
    optimizers={name:torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=.01) for name,head in heads.items()}
    history=[];reason='two_complete_epochs'
    try:
        for epoch in (1,2):
            for head in heads.values():head.train()
            sums={name:0. for name in NAMES};valid_counts={name:0 for name in NAMES}
            for step,index in enumerate(np.random.default_rng(seed+epoch).permutation(len(train))):
                budget();record=train[int(index)];image_features=features(record)
                for name in NAMES:
                    torch.manual_seed(seed+epoch*10000+step)
                    points,pairs,valid,labels,_=tensors(record,name,True);sampled=model.bilinear_sampler(image_features,points)
                    logits,_=heads[name](points,sampled,pairs,valid)
                    loss=(F.binary_cross_entropy_with_logits(logits.squeeze(-1),labels,reduction='none')*valid).sum()/valid.sum()
                    if not torch.isfinite(loss):raise ValueError('Nonfinite controlled-head loss')
                    optimizers[name].zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(heads[name].parameters(),1.);optimizers[name].step()
                    sums[name]+=float(loss.detach());valid_counts[name]+=int(valid.sum())
                if (step+1)%100==0:print(json.dumps({'epoch':epoch,'step':step+1,'seconds':time.monotonic()-started}),flush=True)
            selected=evaluate(epoch)
            for name in NAMES:
                if selected[name]['macro_brier']<best[name]['macro_brier']:
                    best[name]=selected[name];best_epochs[name]=epoch;save(name,epoch,selected[name])
            row={'epoch':epoch,'mean_training_loss':{name:value/len(train) for name,value in sums.items()},
                 'valid_training_queries':valid_counts,'selection':selected,'best_epochs':dict(best_epochs),'seconds':time.monotonic()-started}
            history.append(row);(out/'progress.json').write_text(json.dumps({'history':history,'best':best},indent=2));print(json.dumps(row),flush=True)
    except TimeoutError:
        reason='execution_budget'
        for name in NAMES:save(name,epoch,None,partial=True)
    assert signature(model.image_encoder)==encoder_before and signature(model.map_decoder)==decoder_before
    control,native=best['gt_bfs'],best['native_path']
    gate=(len(history)==2 and native['defined_ap_sources']>=8 and native['macro_brier']<=control['macro_brier']-.01
          and native['macro_ap']>=control['macro_ap']-.02)
    report={'complete':True,'stop_reason':reason,'protocol':protocol,'initial_selection':baseline,'history':history,'best':best,'best_epochs':best_epochs,
            'native_path_expansion_gate_passed':bool(gate),'encoder_and_map_decoder_unchanged':True,
            'head_sha256':{name:hashlib.file_digest((run/(name+'_best.pt')).open('rb'),'sha256').hexdigest() for name in NAMES},
            'wall_seconds':time.monotonic()-started,'scope':'Matched common-cohort development pilot; selection event is a corridor proxy, no risk guarantee'}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'finished':True,'gate':bool(gate),'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        folder=Path('experiments/results/2026-12-08/target_alignment');folder.mkdir(parents=True,exist_ok=True)
        (folder/'failure.json').write_text(json.dumps({'error_type':type(error).__name__,'message':str(error)},indent=2));raise

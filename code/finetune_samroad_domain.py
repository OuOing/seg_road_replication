"""Bounded frozen-encoder domain adaptation with source roles preserved."""
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from samroad_domain_data import DomainData,heads
from samroad_inference_adapter import load_author_model


SEED=20261208


def signature(module):
    digest=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    started=time.monotonic();deadline=started+900
    os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
    torch.set_num_threads(2);torch.manual_seed(SEED);np.random.seed(SEED)
    run=Path('runs/samroad_domain_decoder');out=Path('experiments/results/2026-12-08/samroad_domain_decoder')
    run.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    if (run/'best.pt').exists() or (out/'summary.json').exists():raise FileExistsError('Existing domain run must not be overwritten')
    verified=json.loads(Path('runs/samroad_assets/verified.json').read_text());checkpoint=Path(verified['file'])
    assert hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()==verified['sha256']
    model,config,ast_hashes=load_author_model('runs/vendor/sam_road')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True);model.load_state_dict(state['state_dict'],strict=True);del state
    for parameter in model.parameters():parameter.requires_grad=False
    for module in (model.map_decoder,model.topo_net):
        for parameter in module.parameters():parameter.requires_grad=True
    encoder_before=signature(model.image_encoder);model.eval().to('cuda')
    data=DomainData(config,run/'embeddings');fit=[p for p in data.patches if p['role']=='backbone_fit'];select=[p for p in data.patches if p['role']=='backbone_select']
    roles=json.loads(Path('data/wildroad_train/source_roles.json').read_text())
    assert len(fit)==488 and len(select)==72
    assert {p['source'] for p in fit}==set(roles['backbone_fit']) and {p['source'] for p in select}==set(roles['backbone_select'])
    protocol={'seed':SEED,'roles':roles,'fit_patches':len(fit),'selection_patches':len(select),'max_epochs':4,'budget_seconds':900,
              'frozen_encoder':True,'learning_rate':1e-4,'weight_decay':.01,'batch_size':1,'gradient_clip_norm':1.,
              'fp32_embedding_cache':True,'no_image_augmentation':True,'model':verified,'encoder_tensor_sha256':encoder_before,
              'preparation_sha256':hashlib.file_digest(Path('data/wildroad_train/prepared.json').open('rb'),'sha256').hexdigest(),
              'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_samroad_domain_pilot_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
              'author_forward_ast':ast_hashes,'torch_version':str(torch.__version__),'thresholds':{'road':.364,'keypoint':.248,'topology':.5},
              'target':'Synthetic CV three-pixel centerline band, degree!=2 disks, author teacher-forced graph queries; not surface/real-turn truth'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    def budget():
        if time.monotonic()>=deadline:raise TimeoutError('Declared fifteen-minute execution budget')
    def save(name,epoch,metrics):
        file=run/name;temporary=file.with_suffix('.part')
        torch.save({'state_dict':model.state_dict(),'epoch':epoch,'metrics':metrics,'protocol':protocol},temporary);temporary.replace(file)
    smoke=[]
    first_sources=sorted(roles['backbone_fit'])[:3]
    for source in first_sources:
        patch=next(p for p in fit if p['source']==source);batch=data.load(patch,SEED)
        assert torch.isfinite(batch['points']).all() and torch.isfinite(batch['masks']).all()
        valid=int(batch['valid'].sum());smoke.append({'source':source,'stem':patch['stem'],'valid_queries':valid,'road_pixels':int(batch['masks'][0,:,:,1].sum())})
    if not any(r['valid_queries'] for r in smoke):raise ValueError('Three-source topology query gate failed')
    (out/'smoke.json').write_text(json.dumps(smoke,indent=2));print(json.dumps({'smoke':smoke}),flush=True)
    embedding_records=[]
    for i,patch in enumerate(data.patches):
        budget();embedding_records.append(data.cache_features(model,patch))
        if i==0:
            print(json.dumps({'embedding_layout':embedding_records[-1]}),flush=True)
            batch=data.load(patch,SEED);rgb=torch.tensor(np.array(Image.open(data.root/'images'/(patch['stem']+'.png')))[None],dtype=torch.float32,device='cuda')
            with torch.no_grad():
                original=model(rgb,batch['points'].to('cuda'),batch['pairs'].to('cuda'),batch['valid'].to('cuda'))
                cached=heads(model,data.feature(patch),batch)
            print(json.dumps({'mask_max_abs_difference':float((original[0]-cached[0]).abs().max()),
                              'topology_max_abs_difference':float((original[2]-cached[1]).abs().max())}),flush=True)
            assert torch.allclose(original[0],cached[0],atol=1e-6,rtol=1e-5)
            assert torch.allclose(original[2],cached[1],atol=1e-6,rtol=1e-5)
            print(json.dumps({'cached_heads_match_author_forward':True}),flush=True)
        if (i+1)%32==0:print(json.dumps({'embeddings':i+1,'seconds':time.monotonic()-started}),flush=True)
    (out/'embeddings.json').write_text(json.dumps({'initial_model_sha256':verified['sha256'],'records':embedding_records},indent=2))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=.01)
    def epoch(patches,number,training):
        begin=time.monotonic();model.train(training);model.image_encoder.eval()
        order=np.random.default_rng(SEED+number).permutation(len(patches)) if training else np.arange(len(patches))
        sums={name:0. for name in ('loss','mask_loss','topology_loss','road_tp','road_fp','road_fn','road_predicted','road_pixels','keypoint_tp','keypoint_fp','keypoint_fn','topology_tp','topology_fp','topology_fn','valid_queries','empty_topology_batches')}
        for step,index in enumerate(order):
            budget();patch=patches[int(index)];batch=data.load(patch,SEED+number*10000+int(index) if training else SEED+1000000+int(index))
            with torch.set_grad_enabled(training):
                mask_logits,topo_logits=heads(model,data.feature(patch),batch)
                truth=batch['masks'].to('cuda');connected=batch['connected'].to('cuda');valid=batch['valid'].to('cuda')
                mask_loss=F.binary_cross_entropy_with_logits(mask_logits,truth)
                topo=F.binary_cross_entropy_with_logits(topo_logits.squeeze(-1),connected,reduction='none')
                topo_loss=(topo*valid).sum()/valid.sum() if valid.any() else topo.sum()*0
                loss=mask_loss+topo_loss
                if not torch.isfinite(loss):raise ValueError('Nonfinite training/selection loss')
                if training:
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
                    optimizer.step()
            with torch.no_grad():
                sums['loss']+=float(loss);sums['mask_loss']+=float(mask_loss);sums['topology_loss']+=float(topo_loss)
                predictions=torch.sigmoid(mask_logits)*255
                for channel,name,threshold in ((0,'keypoint',.248),(1,'road',.364)):
                    pred=predictions[:,:,:,channel].to(torch.uint8)>threshold*255;target=truth[:,:,:,channel]>.5
                    sums[name+'_tp']+=int((pred&target).sum());sums[name+'_fp']+=int((pred&~target).sum());sums[name+'_fn']+=int((~pred&target).sum())
                    if name=='road':sums['road_predicted']+=int(pred.sum());sums['road_pixels']+=pred.numel()
                pred=torch.sigmoid(topo_logits.squeeze(-1))>.5;target=connected>.5
                sums['topology_tp']+=int((pred&target&valid).sum());sums['topology_fp']+=int((pred&~target&valid).sum());sums['topology_fn']+=int((~pred&target&valid).sum())
                sums['valid_queries']+=int(valid.sum());sums['empty_topology_batches']+=int(not valid.any())
            if training and (step+1)%100==0:print(json.dumps({'epoch':number,'step':step+1,'loss':float(loss),'seconds':time.monotonic()-started}),flush=True)
        for name in ('loss','mask_loss','topology_loss'):sums[name]/=len(patches)
        for name in ('road','keypoint','topology'):
            tp,fp,fn=[sums[name+'_'+field] for field in ('tp','fp','fn')]
            sums[name+'_iou']=tp/(tp+fp+fn) if tp+fp+fn else None
            sums[name+'_f1']=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
        sums['road_predicted_ratio']=sums['road_predicted']/sums['road_pixels'];sums['seconds']=time.monotonic()-begin
        return sums
    baseline=epoch(select,0,False);best=baseline;best_epoch=0;stale=0;history=[]
    save('best.pt',0,baseline);save('initial.pt',0,baseline)
    print(json.dumps({'initialization':baseline,'elapsed':time.monotonic()-started}),flush=True)
    status={'complete':False,'initialization':baseline,'history':history,'best_epoch':0,'phase':'training'}
    (out/'progress.json').write_text(json.dumps(status,indent=2))
    reason='four_complete_epochs'
    try:
        for number in range(1,5):
            budget();train=epoch(fit,number,True);selection=epoch(select,number,False)
            improved=selection['road_iou']>best['road_iou'] or (selection['road_iou']==best['road_iou'] and selection['topology_f1']>best['topology_f1'])
            if improved:best=selection;best_epoch=number;stale=0;save('best.pt',number,selection)
            else:stale+=1
            save('last.pt',number,selection)
            row={'epoch':number,'train':train,'selection':selection,'best_epoch':best_epoch,'elapsed':time.monotonic()-started};history.append(row)
            with (run/'history.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            status.update(best_epoch=best_epoch);(out/'progress.json').write_text(json.dumps(status,indent=2));print(json.dumps(row),flush=True)
            if number==2 and (best['road_iou']-baseline['road_iou']<.01 or best['road_predicted_ratio']==0):reason='two_epoch_learnability_gate_failed';break
            if stale>=2:reason='two_stale_epochs';break
    except TimeoutError:
        reason='fifteen_minute_budget';save('partial.pt',number,{'epoch_complete':False})
    assert signature(model.image_encoder)==encoder_before
    summary={'complete':True,'stop_reason':reason,'protocol':protocol,'initialization':baseline,'history':history,'best_epoch':best_epoch,'best_selection':best,
             'encoder_unchanged':True,'best_checkpoint_sha256':hashlib.file_digest((run/'best.pt').open('rb'),'sha256').hexdigest(),
             'learnability_gate_passed':len(history)>=2 and best['road_iou']-baseline['road_iou']>=.01 and best['road_predicted_ratio']>0,
             'wall_seconds':time.monotonic()-started,'scope':'Nine-source selection, synthetic masks and teacher-forced graph queries only; no native predicted-graph claim'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({'finished':True,'reason':reason,'best_epoch':best_epoch,'wall_seconds':summary['wall_seconds']}),flush=True)


if __name__=='__main__':main()

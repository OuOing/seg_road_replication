"""One bounded domain-adaptation run, keeping future connection sources out."""

import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import RoadDataset,collect_image_mask_pairs,select_pairs_from_list
from loss import SegRoadLoss
from metrics import confusion_counts,merge_counts,metrics_from_counts
from model import SegRoad
from train import run_epoch,save_checkpoint,set_seed


MODEL_SHA = '852b8c9f73b162fab98247cd505d5a4df5cb682d55ea0a2d97a5c4ea1423c288'


class BudgetExceeded(RuntimeError):
    pass


class DeadlineLoader:
    def __init__(self,loader,deadline):
        self.loader,self.deadline = loader,deadline

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            if time.monotonic()>=self.deadline:
                raise BudgetExceeded('Declared stage wall-clock budget reached')
            yield batch


def main():
    started = time.monotonic()
    torch.set_num_threads(2)
    set_seed(20261207)
    root = Path('data/wildroad_train')
    run = Path('runs/wildroad_finetune')
    out = Path('experiments/results/2026-12-07/wildroad_finetune')
    run.mkdir(exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    if (run/'history.jsonl').exists() or (run/'best.pt').exists():
        raise FileExistsError('Existing run evidence must not be overwritten')
    data_file = root/'prepared.json'
    data = json.loads(data_file.read_text())
    if not data['complete']:
        raise ValueError('Training data not fully prepared')
    original = Path('runs/mass_roads/full_1108/stage_2/best.pt')
    with original.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==MODEL_SHA
    roles = json.loads((root/'source_roles.json').read_text())
    all_pairs = collect_image_mask_pairs(root/'images',root/'masks')
    fit = select_pairs_from_list(all_pairs,root/'splits/backbone_fit.txt')
    select = select_pairs_from_list(all_pairs,root/'splits/backbone_select.txt')
    assert {p[0].stem.rsplit('_p',1)[0] for p in fit}==set(roles['backbone_fit'])
    assert {p[0].stem.rsplit('_p',1)[0] for p in select}==set(roles['backbone_select'])
    train_loader = DataLoader(RoadDataset(fit,augment=True),batch_size=2,shuffle=True,num_workers=0)
    val_loader = DataLoader(RoadDataset(select,augment=False),batch_size=2,shuffle=False,num_workers=0)
    model = SegRoad(model_size='s').to('cuda')
    model.load_state_dict(torch.load(original,map_location='cuda')['model'])
    optimizer = torch.optim.AdamW(model.parameters(),lr=5e-5)
    positive = torch.tensor([10.],device='cuda')
    criterion = SegRoadLoss(alpha=.2,pos_weight_seg=positive,pos_weight_con=positive,dice_weight=1.)
    protocol = {'seed':20261207,'learning_rate':5e-5,'batch_size':2,'max_epochs':6,'patience':3,
                'training_threshold':.5,'threshold_grid':[.3,.5,.7],'maximum_seconds':3600,
                'initial_checkpoint_sha256':MODEL_SHA,'preparation_sha256':hashlib.sha256(data_file.read_bytes()).hexdigest(),
                'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-07_wildroad_finetune_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
                'train_patches':len(fit),'selection_patches':len(select),'source_role_counts':data['role_counts'],
                'target':data['target'],'torch_version':str(torch.__version__),'cuda_launch_blocking':os.environ.get('CUDA_LAUNCH_BLOCKING')}
    protocol['recovered_subset_only']=data.get('recovered_subset_only',False)
    if protocol['recovered_subset_only']:
        amendment=Path('experiments/2026-12-07_wildroad_archive_recovery_amendment.md')
        protocol['recovery_amendment_sha256_lf']=hashlib.sha256(amendment.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    train_deadline,final_deadline = started+3300,started+3600
    baseline = run_epoch(model,DeadlineLoader(val_loader,train_deadline),criterion,None,'cuda',False)
    if not math.isfinite(baseline['loss']):
        raise ValueError('Nonfinite initialization loss')
    best_iou,best_epoch,stale = baseline['iou'],0,0
    best_metrics = baseline
    history = []
    status = {'complete':False,'phase':'training','initialization_metrics':baseline,'epochs':history,'protocol':protocol}
    (out/'progress.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    save_checkpoint({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':0,
                     'metrics':baseline,'protocol':protocol},run/'best.pt')
    print(json.dumps({'initialization':baseline}),flush=True)
    stop_reason = 'maximum_six_epochs'
    for epoch in range(1,7):
        if history:
            estimate = history[-1]['train']['elapsed_seconds']+history[-1]['selection']['elapsed_seconds']
            if time.monotonic()+estimate>=train_deadline:
                stop_reason='insufficient_budget_for_next_complete_epoch'
                break
        try:
            train_metrics = run_epoch(model,DeadlineLoader(train_loader,train_deadline),criterion,optimizer,'cuda',True,
                                      log_interval=50,phase=f'epoch{epoch}_fit')
            with torch.no_grad():
                selection = run_epoch(model,DeadlineLoader(val_loader,train_deadline),criterion,None,'cuda',False)
        except BudgetExceeded:
            stop_reason='budget_during_incomplete_epoch'
            save_checkpoint({'model':model.state_dict(),'epoch':epoch,'epoch_complete':False,'protocol':protocol},run/'partial.pt')
            break
        if not math.isfinite(train_metrics['loss']) or not math.isfinite(selection['loss']):
            stop_reason='nonfinite_loss'
            break
        improved = selection['iou']>best_iou
        if improved:
            best_iou,best_epoch,stale,best_metrics = selection['iou'],epoch,0,selection
        else:
            stale+=1
        checkpoint = {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
                      'epoch_complete':True,'metrics':selection,'best_iou':best_iou,'best_epoch':best_epoch,
                      'epochs_without_improvement':stale,'protocol':protocol}
        save_checkpoint(checkpoint,run/'last.pt')
        if improved:
            save_checkpoint(checkpoint,run/'best.pt')
        row = {'epoch':epoch,'train':train_metrics,'selection':selection,'best_epoch':best_epoch,
               'elapsed_seconds':time.monotonic()-started}
        history.append(row)
        with (run/'history.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row)+'\n')
        (out/'progress.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
        print(json.dumps(row),flush=True)
        if epoch==2 and (best_iou-baseline['iou']<.005 or best_metrics['predicted_positive_ratio']==0):
            stop_reason='two_epoch_learnability_gate_failed'
            break
        if stale>=3:
            stop_reason='three_stale_epochs'
            break
    # One best-checkpoint inference pass supports all declared thresholds.
    best_file = run/'best.pt'
    model.load_state_dict(torch.load(best_file,map_location='cuda')['model'])
    model.eval()
    cache = run/'selection_probabilities'
    cache.mkdir(exist_ok=True)
    threshold_counts = {str(t):[] for t in (.3,.5,.7)}
    try:
        with torch.inference_mode():
            for index,(images,masks,_) in enumerate(DeadlineLoader(val_loader,final_deadline)):
                logits,_ = model(images.to('cuda'))
                probability = torch.sigmoid(logits)[:,0].cpu().numpy()
                truth = masks[:,0].numpy()>=.5
                for t,counts in threshold_counts.items():
                    counts.append(confusion_counts(probability>=float(t),truth))
                for j in range(len(images)):
                    stem = select[index*2+j][0].stem
                    np.savez_compressed(cache/(stem+'.npz'),probability=probability[j],target=truth[j])
        threshold_results = {t:metrics_from_counts(merge_counts(c)) for t,c in threshold_counts.items()}
        chosen = max(threshold_results,key=lambda t:threshold_results[t]['iou'])
    except BudgetExceeded:
        threshold_results,chosen = None,None
        stop_reason+=';threshold_pass_budget_exceeded'
    with best_file.open('rb') as stream:
        best_hash = hashlib.file_digest(stream,'sha256').hexdigest()
    status.update({'complete':True,'phase':'finished','stop_reason':stop_reason,'best_epoch':best_epoch,
                   'best_checkpoint_sha256':best_hash,'best_selection_iou_at_point5':best_iou,
                   'threshold_results':threshold_results,'selected_threshold':float(chosen) if chosen else None,
                   'wall_seconds':time.monotonic()-started,
                   'scope':'Development centerline-band segmentation, not native graph/turn accuracy or calibrated repair risk'})
    (out/'summary.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    (out/'progress.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in status.items() if k not in ('epochs','protocol')}),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        folder = Path('experiments/results/2026-12-07/wildroad_finetune')
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'failure.json').write_text(json.dumps({'phase':'failed','error':str(error)},indent=2),encoding='utf-8')
        raise

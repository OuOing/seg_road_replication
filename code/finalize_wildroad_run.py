"""Finalize the completed local run after fixing a TorchVersion metadata object.

Only a locally generated checkpoint is allowlisted for this one known class.
The original checkpoint is retained, and model tensor bytes must stay identical.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import RoadDataset,collect_image_mask_pairs,select_pairs_from_list
from metrics import confusion_counts,merge_counts,metrics_from_counts
from model import SegRoad
from train import save_checkpoint


def tensor_digest(state):
    digest=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def repair_owned_checkpoint(file):
    with file.open('rb') as stream:
        before=hashlib.file_digest(stream,'sha256').hexdigest()
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        state=torch.load(file,map_location='cpu',weights_only=True)
    digest=tensor_digest(state['model'])
    state['protocol']['torch_version']=str(state['protocol']['torch_version'])
    backup=file.with_suffix('.before_metadata_fix.pt')
    if backup.exists():
        raise FileExistsError('Original checkpoint backup already exists')
    shutil.copyfile(file,backup)
    save_checkpoint(state,file)
    restored=torch.load(file,map_location='cpu',weights_only=True)
    assert tensor_digest(restored['model'])==digest
    with file.open('rb') as stream:
        after=hashlib.file_digest(stream,'sha256').hexdigest()
    return {'original_sha256':before,'canonical_sha256':after,'model_tensor_sha256':digest,
            'model_unchanged':True,'backup':backup.name}


def main():
    started=time.monotonic()
    torch.set_num_threads(2)
    run=Path('runs/wildroad_finetune')
    out=Path('experiments/results/2026-12-07/wildroad_finetune')
    if (out/'summary.json').exists():
        raise FileExistsError('Completed summary already exists')
    status=json.loads((out/'progress.json').read_text())
    history=[json.loads(row) for row in (run/'history.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in history]==list(range(1,7))
    repairs={name:repair_owned_checkpoint(run/name) for name in ('best.pt','last.pt')}
    best=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    assert best['epoch']==max(history,key=lambda r:r['selection']['iou'])['epoch']
    root=Path('data/wildroad_train')
    pairs=select_pairs_from_list(collect_image_mask_pairs(root/'images',root/'masks'),root/'splits/backbone_select.txt')
    loader=DataLoader(RoadDataset(pairs),batch_size=2,shuffle=False)
    model=SegRoad(model_size='s').to('cuda')
    model.load_state_dict(best['model']);model.eval()
    cache=run/'selection_probabilities'
    cache.mkdir(exist_ok=True)
    counts={str(t):[] for t in (.3,.5,.7)}
    with torch.inference_mode():
        for index,(images,masks,_) in enumerate(loader):
            if time.monotonic()-started>300:
                raise TimeoutError('Five-minute finalization budget reached')
            logits,_=model(images.to('cuda'))
            probability=torch.sigmoid(logits)[:,0].cpu().numpy()
            truth=masks[:,0].numpy()>=.5
            for threshold,records in counts.items():
                records.append(confusion_counts(probability>=float(threshold),truth))
            for j in range(len(images)):
                stem=pairs[index*2+j][0].stem
                np.savez_compressed(cache/(stem+'.npz'),probability=probability[j],target=truth[j])
    metrics={t:metrics_from_counts(merge_counts(records)) for t,records in counts.items()}
    chosen=max(metrics,key=lambda t:metrics[t]['iou'])
    status.update({'complete':True,'phase':'finished','stop_reason':'maximum_six_epochs',
                   'best_epoch':best['epoch'],'best_checkpoint_sha256':repairs['best.pt']['canonical_sha256'],
                   'best_selection_iou_at_point5':best['metrics']['iou'],'threshold_results':metrics,
                   'selected_threshold':float(chosen),'training_wall_seconds':history[-1]['elapsed_seconds'],
                   'finalization_wall_seconds':time.monotonic()-started,'metadata_repairs':repairs,
                   'scope':'Recovered-subset centerline-band segmentation; not graph/turn accuracy or calibrated repair risk'})
    (out/'summary.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    (out/'progress.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    driver={'phase':'finished_after_metadata_fix','completed_epochs':6,'model_parameters_unchanged':True,
            'original_failure_retained':'runs/wildroad_domain_recovery_stage.log'}
    (out/'driver_status.json').write_text(json.dumps(driver,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in status.items() if k not in ('epochs','protocol','metadata_repairs')}),flush=True)


if __name__=='__main__':
    main()

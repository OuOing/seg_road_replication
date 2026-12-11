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
import torch

from analyze_samroad_native_confidence import native_queries,metric
from clip_reference_graph import clip_reference_graph
from compare_cached_alignment import calibrated
from paired_native_inference import infer_paired
from prepare_wildroad_validation import plain_graph
from samroad_inference_adapter import load_author_model


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-11/external_frozen_pilot');out.mkdir(exist_ok=True);run=Path('runs/external_frozen_pilot');run.mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing external pilot')
    train=json.loads(Path('experiments/results/2026-12-08/target_alignment/summary.json').read_text());base=Path('runs/samroad_domain_decoder/best.pt');head_file=Path('runs/target_alignment/native_path_best.pt')
    assert hashlib.file_digest(base.open('rb'),'sha256').hexdigest()==train['protocol']['base_checkpoint_sha256'] and hashlib.file_digest(head_file.open('rb'),'sha256').hexdigest()==train['head_sha256']['native_path']
    torch.set_num_threads(2);model,config,_=load_author_model('runs/vendor/sam_road');model.load_state_dict(torch.load(base,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    head=copy.deepcopy(model.topo_net);head.load_state_dict(torch.load(head_file,map_location='cpu',weights_only=True)['topo_state_dict'],strict=True);model.eval().to('cuda');head.eval().to('cuda');config.INFER_BATCH_SIZE=1
    def budget():
        if time.monotonic()-start>300:raise TimeoutError('Five-minute external pilot budget')
    records=[];total=0
    for number in (2500,2501,2502):
        begin=time.monotonic();source=str(number);image_file=Path(f'data/global_scale_pilot/region_{number}_sat.png');rgb=np.array(Image.open(image_file).convert('RGB'));assert rgb.shape[:2]==(2048,2048)
        cache,other,error=infer_paired(model,head,rgb,config,budget);assert error==0. and np.isfinite(cache['probability'][cache['covered']]).all()
        folder=run/source;folder.mkdir(exist_ok=True);a=folder/'baseline.npz';b=folder/'alternate.npz';np.savez_compressed(a,**cache);np.savez_compressed(b,**other);total+=a.stat().st_size+b.stat().st_size
        if total>300_000_000:raise ValueError('External cache cap exceeded')
        record={'source':source,'nodes':len(cache['points_rc']),'baseline_edges':len(cache['accepted_undirected_edges']),'baseline_replay_error':error,
            'image_sha256':hashlib.file_digest(image_file.open('rb'),'sha256').hexdigest(),'baseline_sha256':hashlib.file_digest(a.open('rb'),'sha256').hexdigest(),'alternate_sha256':hashlib.file_digest(b.open('rb'),'sha256').hexdigest(),'inference_seconds':time.monotonic()-begin}
        records.append(record);(out/'progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps(record),flush=True)
        if len(records)==1 and record['inference_seconds']>120:raise RuntimeError('First-source timing gate failed')
    (out/'predictions_frozen.json').write_text(json.dumps({'records':records},indent=2))
    from graph_corridor import GraphCorridorReference
    numeric_file=Path('experiments/results/2026-12-08/matched_calibration/models_numeric.json');numeric=json.loads(numeric_file.read_text());rows=[]
    for record in records:
        budget();source=record['source'];folder=run/source
        with np.load(folder/'baseline.npz',allow_pickle=False) as bundle:cache={key:bundle[key] for key in bundle.files}
        with np.load(folder/'alternate.npz',allow_pickle=False) as bundle:other={key:bundle[key] for key in bundle.files}
        grouped={}
        for edge,p in zip(other['query_edges'],other['edge_scores']):
            key=tuple(sorted(map(int,edge)));grouped[key]=max(grouped.get(key,0.),float(p))
        gt_file=Path(f'data/global_scale_pilot/region_{source}_graph_gt.pickle');truth=clip_reference_graph(plain_graph(gt_file.read_bytes()),[64,64,1984,1984]);ref=GraphCorridorReference(truth,scale=1)
        record['gt_sha256']=hashlib.sha256(gt_file.read_bytes()).hexdigest();current=[]
        for row,path in native_queries(cache,np.asarray([1.,1.])):
            budget();a,b=[ref.evaluate(path,radius=r) for r in (4.,8.)];assert not a['graph_supported_proxy'] or b['graph_supported_proxy']
            current.append({'source':source,**row,'native_path':grouped[(row['first'],row['last'])],'label4':int(a['graph_supported_proxy']),'label8':int(b['graph_supported_proxy'])})
        if current:
            maps=calibrated(current,numeric)
            for i,row in enumerate(current):row.update({n:float(p[i]) for n,p in maps.items()})
        rows.extend(current);record.update(queries=len(current),positive4=sum(r['label4'] for r in current),positive8=sum(r['label8'] for r in current))
        record['metrics']={}
        for name in ('score_max','matched_platt','matched_geometry','native_path'):
            y=np.asarray([r['label4'] for r in current]);p=np.asarray([r[name] for r in current]);accepted=p>.5
            record['metrics'][name]={'strict':metric(y,p),'relaxed':metric([r['label8'] for r in current],p),'accepted':int(accepted.sum()),'accepted_strict_negative':int(((y==0)&accepted).sum())}
    if rows:
        stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);(out/'candidates.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode('utf-8'),mtime=0))
    report={'scope':'Three fixed previously viewed Global-Scale training-directory images; external-source frozen development pilot, no independent-geographic claim',
        'records':records,'cache_bytes':total,'all_candidate_count':len(rows),'base_sha256':train['protocol']['base_checkpoint_sha256'],'head_sha256':train['head_sha256']['native_path'],
        'numeric_sha256':hashlib.sha256(numeric_file.read_bytes()).hexdigest(),'wall_seconds':time.monotonic()-start,
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_external_frozen_pilot_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'sources':[{k:r[k] for k in ('source','nodes','queries','positive4','metrics')} for r in records],'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()

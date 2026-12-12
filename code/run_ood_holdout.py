import argparse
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
from audit_policy_conditioning import structural_change
from clip_reference_graph import clip_reference_graph
from compare_cached_alignment import calibrated
from paired_native_inference import infer_paired
from prepare_wildroad_validation import plain_graph
from samroad_inference_adapter import load_author_model


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--phase",choices=("predict","evaluate"),required=True);args=parser.parse_args()
    start=time.monotonic();out=Path('experiments/results/2026-12-11/ood_holdout');out.mkdir(exist_ok=True);run=Path('runs/ood_holdout');run.mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing external pilot')
    protocol=json.loads((out/'protocol.json').read_text());protocol_sha=hashlib.sha256((out/'protocol.json').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    train=json.loads(Path('experiments/results/2026-12-08/target_alignment/summary.json').read_text());base=Path('runs/samroad_domain_decoder/best.pt');head_file=Path('runs/target_alignment/native_path_best.pt')
    assert hashlib.file_digest(base.open('rb'),'sha256').hexdigest()==train['protocol']['base_checkpoint_sha256'] and hashlib.file_digest(head_file.open('rb'),'sha256').hexdigest()==train['head_sha256']['native_path']
    assert train['protocol']['base_checkpoint_sha256']==protocol['base_checkpoint_sha256'] and train['head_sha256']['native_path']==protocol['selected_head_sha256']
    def budget():
        limit=600 if args.phase=='predict' else 300
        if time.monotonic()-start>limit:raise TimeoutError('Frozen holdout process budget exceeded')
    if args.phase=='predict':
        if (out/'predictions_frozen.json').exists():raise FileExistsError('Frozen predictions exist; do not rerun')
        acquired=json.loads((out/'images_acquired.json').read_text());assert len(acquired['records'])==13 and acquired['protocol_sha256_lf']==protocol_sha
        torch.set_num_threads(2);model,config,_=load_author_model('runs/vendor/sam_road');model.load_state_dict(torch.load(base,map_location='cpu',weights_only=True)['state_dict'],strict=True)
        head=copy.deepcopy(model.topo_net);head.load_state_dict(torch.load(head_file,map_location='cpu',weights_only=True)['topo_state_dict'],strict=True);model.eval().to('cuda');head.eval().to('cuda');config.INFER_BATCH_SIZE=1
        records=[];total=0
        for number in protocol['sample_ids']:
            begin=time.monotonic();source='ood_'+str(number);image_file=Path(f'data/global_scale_ood_holdout/region_{number}_sat.png')
            expected=next(v for v in protocol['samples'] if v['image']['path'].endswith('/region_'+str(number)+'_sat.png'))['image']['sha256']
            assert hashlib.file_digest(image_file.open('rb'),'sha256').hexdigest()==expected
            rgb=np.array(Image.open(image_file).convert('RGB'));assert rgb.shape[:2]==(2048,2048)
            cache,other,error=infer_paired(model,head,rgb,config,budget);assert error==0. and np.isfinite(cache['probability'][cache['covered']]).all()
            folder=run/source;folder.mkdir(exist_ok=True);a=folder/'baseline.npz';b=folder/'alternate.npz';np.savez_compressed(a,**cache);np.savez_compressed(b,**other);total+=a.stat().st_size+b.stat().st_size
            if total>500_000_000:raise ValueError('External cache cap exceeded')
            record={'source':source,'tile_id':number,'nodes':len(cache['points_rc']),'baseline_edges':len(cache['accepted_undirected_edges']),'baseline_replay_error':error,
                'image_sha256':hashlib.file_digest(image_file.open('rb'),'sha256').hexdigest(),'baseline_sha256':hashlib.file_digest(a.open('rb'),'sha256').hexdigest(),'alternate_sha256':hashlib.file_digest(b.open('rb'),'sha256').hexdigest(),'inference_seconds':time.monotonic()-begin}
            records.append(record);(out/'progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps(record),flush=True)
            if len(records)==1 and record['inference_seconds']>120:raise RuntimeError('First-source timing gate failed')
        assert len(records)==13
        (out/'predictions_frozen.json').write_text(json.dumps({'records':records,'protocol_sha256_lf':protocol_sha},indent=2))
        return
    frozen=json.loads((out/'predictions_frozen.json').read_text());assert frozen['protocol_sha256_lf']==protocol_sha
    records=frozen['records'];assert len(records)==13 and {r['tile_id'] for r in records}==set(protocol['sample_ids'])
    acquired=json.loads((out/'graphs_acquired.json').read_text());assert len(acquired['records'])==13 and acquired['protocol_sha256_lf']==protocol_sha
    total=sum((run/r['source']/file).stat().st_size for r in records for file in ('baseline.npz','alternate.npz'))
    from graph_corridor import GraphCorridorReference
    numeric_file=Path('experiments/results/2026-12-08/matched_calibration/models_numeric.json');numeric=json.loads(numeric_file.read_text());rows=[]
    for record in records:
        budget();source=record['source'];folder=run/source
        for filename,key in (('baseline.npz','baseline_sha256'),('alternate.npz','alternate_sha256')):
            assert hashlib.file_digest((folder/filename).open('rb'),'sha256').hexdigest()==record[key]
        with np.load(folder/'baseline.npz',allow_pickle=False) as bundle:cache={key:bundle[key] for key in bundle.files}
        with np.load(folder/'alternate.npz',allow_pickle=False) as bundle:other={key:bundle[key] for key in bundle.files}
        grouped={}
        for edge,p in zip(other['query_edges'],other['edge_scores']):
            key=tuple(sorted(map(int,edge)));grouped[key]=max(grouped.get(key,0.),float(p))
        gt_file=Path('data/global_scale_ood_holdout')/('region_'+str(record['tile_id'])+'_graph_gt.pickle');truth=clip_reference_graph(plain_graph(gt_file.read_bytes()),[64,64,1984,1984]);ref=GraphCorridorReference(truth,scale=1)
        expected=next(v for v in protocol['samples'] if v['graph']['path'].endswith('/region_'+str(record['tile_id'])+'_graph_gt.pickle'))['graph']['sha256']
        assert hashlib.sha256(gt_file.read_bytes()).hexdigest()==expected
        record['gt_sha256']=hashlib.sha256(gt_file.read_bytes()).hexdigest();current=[]
        for row,path in native_queries(cache,np.asarray([1.,1.])):
            budget();a,b=[ref.evaluate(path,radius=r) for r in (4.,8.)];assert not a['graph_supported_proxy'] or b['graph_supported_proxy']
            current.append({'source':source,**row,'native_path':grouped[(row['first'],row['last'])],'label4':int(a['graph_supported_proxy']),'label8':int(b['graph_supported_proxy'])})
        if current:
            maps=calibrated(current,numeric)
            for i,row in enumerate(current):row.update({n:float(p[i]) for n,p in maps.items()})
        rows.extend(current);record.update(queries=len(current),positive4=sum(r['label4'] for r in current),positive8=sum(r['label8'] for r in current))
        key=lambda r:(int(r['first']),int(r['last']))
        base_edges=cache['accepted_undirected_edges'];k=len(base_edges)
        record['graph_structure']={}
        for name in ('native_path','matched_geometry'):
            selected=[key(r) for r in sorted(current,key=lambda r:(-float(r[name]),*key(r)))[:k]]
            record['graph_structure'][name+'_same_k']=structural_change(len(cache['points_rc']),base_edges,selected)
        record['graph_structure']['native_path_05']=structural_change(len(cache['points_rc']),base_edges,[key(r) for r in current if r['native_path']>.5])
        record['metrics']={}
        for name in ('score_max','matched_platt','matched_geometry','native_path'):
            y=np.asarray([r['label4'] for r in current]);p=np.asarray([r[name] for r in current]);accepted=p>.5
            record['metrics'][name]={'strict':metric(y,p),'relaxed':metric([r['label8'] for r in current],p),'accepted':int(accepted.sum()),'accepted_strict_negative':int(((y==0)&accepted).sum())}
        parts=run/'evaluation_parts';parts.mkdir(exist_ok=True)
        checkpoint={'protocol_sha256_lf':protocol_sha,'numeric_sha256':hashlib.sha256(numeric_file.read_bytes()).hexdigest(),
                    'record':record,'rows':current}
        (parts/(source+'.json.gz')).write_bytes(gzip.compress(json.dumps(checkpoint).encode('utf-8'),mtime=0))
        (out/'evaluation_progress.json').write_text(json.dumps({'completed_sources':[r['source'] for r in records if 'metrics' in r]},indent=2))
        print(json.dumps({'evaluated_source':source,'queries':len(current),'completed_sources':sum('metrics' in r for r in records)}),flush=True)
    if rows:
        stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);(out/'candidates.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode('utf-8'),mtime=0))
    models={}
    for name in ('score_max','matched_platt','matched_geometry','native_path'):
        per=[r['metrics'][name]['strict'] for r in records]
        models[name]={'pooled':metric([r['label4'] for r in rows],[r[name] for r in rows]),'macro':{key:float(np.mean([v[key] for v in per if v[key] is not None])) if any(v[key] is not None for v in per) else None for key in ('ap','brier','ece10')},'defined_ap_sources':sum(v['ap'] is not None for v in per),'nonempty_sources':sum(v['n']>0 for v in per)}
    report={'models':models,'protocol_sha256_lf':protocol_sha,'scope':'Thirteen preselected official Global-Scale OOD IDs, first frozen role holdout; geographic independence relative to WildRoad/pretraining not established',
        'records':records,'cache_bytes':total,'all_candidate_count':len(rows),'base_sha256':train['protocol']['base_checkpoint_sha256'],'head_sha256':train['head_sha256']['native_path'],
        'numeric_sha256':hashlib.sha256(numeric_file.read_bytes()).hexdigest(),'wall_seconds':time.monotonic()-start,
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_ood_holdout_protocol.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'models':models,'source_count':len(records),'candidate_count':len(rows),'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()

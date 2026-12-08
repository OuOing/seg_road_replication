"""One frozen source-role-out native evaluation, conditional on development gate."""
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

from analyze_samroad_native_confidence import native_queries
from clip_reference_graph import clip_reference_graph
from finetune_samroad_domain import signature
from graph_corridor import GraphCorridorReference
from paired_native_inference import infer_paired
from samroad_inference_adapter import load_author_model


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-08/alignment_roleout');out.mkdir(parents=True,exist_ok=True)
    run=Path('runs/alignment_roleout');run.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists() or (out/'predictions_frozen.json').exists():raise FileExistsError('Evaluation may not be overwritten')
    comparison=json.loads(Path('experiments/results/2026-12-08/alignment_comparison/summary.json').read_text())['models']
    assert comparison['native_path']['strict']['ap']>comparison['baseline']['strict']['ap']
    assert comparison['native_path']['strict']['brier']<comparison['baseline']['strict']['brier']
    trained=json.loads(Path('experiments/results/2026-12-08/target_alignment/summary.json').read_text());roles_file=Path('data/wildroad_train/source_roles.json')
    roles=json.loads(roles_file.read_text());sources=sorted(roles['connection_calibration']);assert len(sources)==11
    assert not set(sources)&set(roles['backbone_fit']+roles['backbone_select']+roles['connection_fit'])
    torch.set_num_threads(2);model,config,_=load_author_model('runs/vendor/sam_road')
    base=Path('runs/samroad_domain_decoder/best.pt');assert hashlib.file_digest(base.open('rb'),'sha256').hexdigest()==trained['protocol']['base_checkpoint_sha256']
    model.load_state_dict(torch.load(base,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    assert signature(model.image_encoder)==trained['protocol']['encoder_sha256'] and signature(model.map_decoder)==trained['protocol']['map_decoder_sha256']
    head=copy.deepcopy(model.topo_net);file=Path('runs/target_alignment/native_path_best.pt')
    assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==trained['head_sha256']['native_path']
    head.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['topo_state_dict'],strict=True)
    model.eval().to('cuda');head.eval().to('cuda');config.INFER_BATCH_SIZE=1
    def budget():
        if time.monotonic()-start>900:raise TimeoutError('Declared fifteen-minute evaluation budget')
    records=[];total_bytes=0
    for index,source in enumerate(sources):
        budget();begin=time.monotonic();image_file=Path(f'data/wildroad_train/raw/{source}.jpg');image=Image.open(image_file).convert('RGB');w,h=image.size
        gh,gw=round(h*.3/(500/512)),round(w*.3/(500/512));scale=np.asarray([h*.3/gh,w*.3/gw]);rgb=np.array(image.resize((gw,gh),Image.Resampling.BILINEAR))
        cache,alternate,error=infer_paired(model,head,rgb,config,budget)
        assert np.isfinite(cache['probability'][cache['covered']]).all()
        folder=run/source;folder.mkdir(parents=True,exist_ok=True);a=folder/'baseline.npz';b=folder/'alternate.npz'
        np.savez_compressed(a,**cache);np.savez_compressed(b,**alternate);total_bytes+=a.stat().st_size+b.stat().st_size
        if total_bytes>1_000_000_000:raise ValueError('One GB score cache cap exceeded')
        record={'source':source,'original_hw':[h,w],'model_hw':[gh,gw],'actual_gsd_yx':scale.tolist(),'nodes':len(cache['points_rc']),
                'original_edges':len(cache['accepted_undirected_edges']),'seconds':time.monotonic()-begin,'baseline_context_error':error,
                'image_sha256':hashlib.file_digest(image_file.open('rb'),'sha256').hexdigest(),
                'baseline_sha256':hashlib.file_digest(a.open('rb'),'sha256').hexdigest(),'alternate_sha256':hashlib.file_digest(b.open('rb'),'sha256').hexdigest()}
        records.append(record);(out/'progress.json').write_text(json.dumps({'records':records},indent=2));print(json.dumps(record),flush=True)
        if index==2 and (sum(r['nodes']>0 for r in records)<2 or any(r['seconds']>=120 for r in records)):raise RuntimeError('Three-source inference gate failed')
    frozen={'records':records,'role_sources':sources,'roles_sha256':hashlib.sha256(roles_file.read_bytes()).hexdigest(),
            'base_sha256':trained['protocol']['base_checkpoint_sha256'],'head_sha256':trained['head_sha256']['native_path'],
            'cache_bytes':total_bytes,'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_alignment_roleout_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'predictions_frozen.json').write_text(json.dumps(frozen,indent=2))
    rows=[];scores=[];counts=[]
    for record in records:
        budget();source=record['source'];folder=run/source
        with np.load(folder/'baseline.npz',allow_pickle=False) as bundle:cache={key:bundle[key] for key in bundle.files}
        with np.load(folder/'alternate.npz',allow_pickle=False) as bundle:alternate={key:bundle[key] for key in bundle.files}
        grouped={}
        for edge,p in zip(alternate['query_edges'],alternate['edge_scores']):
            key=tuple(sorted(map(int,edge)));grouped[key]=max(grouped.get(key,0.),float(p))
        gh,gw=record['model_hw'];scale=np.asarray(record['actual_gsd_yx'])
        graph=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text());graph['nodes']=(np.asarray(graph['nodes'])*.3).tolist()
        reference=GraphCorridorReference(clip_reference_graph(graph,[64*scale[0],64*scale[1],(gh-64)*scale[0],(gw-64)*scale[1]]),scale=1)
        current=[]
        for row,path in native_queries(cache,scale):
            budget()
            if len(rows)+len(current)>=50000:raise ValueError('Declared whole-cohort candidate cap exceeded')
            strict,relaxed=[reference.evaluate(path,radius=r) for r in (4.,8.)];assert not strict['graph_supported_proxy'] or relaxed['graph_supported_proxy']
            row={'source':source,**row}
            for radius,result in ((4,strict),(8,relaxed)):
                for name in ('start_matched','end_matched','global_reachable','geometry_support_fraction','corridor_feasible','graph_supported_proxy'):row[f'{name}_{radius}m']=result[name]
            current.append(row);scores.append({'source':source,'first':row['first'],'last':row['last'],'label4':int(strict['graph_supported_proxy']),
                                               'label8':int(relaxed['graph_supported_proxy']),'baseline':row['score_max'],'native_path':grouped[(row['first'],row['last'])]})
        rows.extend(current);counts.append({'source':source,'queries':len(current),'strict_positive':sum(r['graph_supported_proxy_4m'] for r in current),'relaxed_positive':sum(r['graph_supported_proxy_8m'] for r in current)})
        print(json.dumps(counts[-1]),flush=True)
    for name,data in (('candidates',rows),('predictions',scores)):
        stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
        (out/(name+'.csv.gz')).write_bytes(gzip.compress(stream.getvalue().encode('utf-8'),mtime=0))
    report={**frozen,'source_counts':counts,'candidate_count':len(rows),'scope':'Eleven prior SegRoad calibration sources; once-only SAM role-out development confirmation, not geographic-independent final test',
            'wall_seconds':time.monotonic()-start}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'completed':True,'candidates':len(rows),'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()

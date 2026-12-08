"""Compare actual fixed GT BFS labels with corridor labels on identical paths."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from graph_corridor import GraphCorridorReference
from samroad_domain_data import DomainData


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-08/samroad_gt_query_semantics');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing GT query semantics audit')
    config=SimpleNamespace(TOPO_SAMPLE_NUM=512,MAX_NEIGHBOR_QUERIES=16,ROAD_NMS_RADIUS=16,NEIGHBOR_RADIUS=64,PATCH_SIZE=512)
    data=DomainData(config,'runs/samroad_gt_query_semantics');selection=[p for p in data.patches if p['role']=='backbone_select']
    records=[];all_rows=[];examples={name:[] for name in ('bfs_positive_corridor_negative','bfs_negative_corridor_positive')}
    for source_index,source in enumerate(sorted({p['source'] for p in selection})):
        begin=time.monotonic();matrix4=np.zeros((2,2),dtype=int);matrix8=matrix4.copy();raw_count=0;unique_count=0;asymmetry=0
        graph=json.loads(Path(f'data/wildroad_train/graphs_json/{source}.json').read_text());reference=GraphCorridorReference(graph,scale=.3)
        for index,patch in enumerate(selection):
            if patch['source']!=source:continue
            batch=data.load(patch,20261208+1000000+index)
            valid=batch['valid'].numpy()[0];pairs=batch['pairs'].numpy()[0][valid];labels=batch['connected'].numpy()[0][valid]>.5
            mapping={}
            for pair,label in zip(pairs,labels):
                key=tuple(map(int,pair));label=bool(label)
                if key in mapping:assert mapping[key]==label
                mapping[key]=label
            raw_count+=len(pairs);unique_count+=len(mapping)
            asymmetry+=sum(mapping[(a,b)]!=mapping[(b,a)] for a,b in mapping if a<b and (b,a) in mapping)
            points=(batch['points'].numpy()[0][:,::-1]+[patch['top'],patch['left']])*(500/512)
            for (first,last),bfs in sorted(mapping.items()):
                if time.monotonic()-start>300:raise TimeoutError('Five-minute GT query semantics budget')
                endpoints=points[[first,last]];length=float(np.linalg.norm(endpoints[1]-endpoints[0]))
                if length<=0:raise ValueError('Valid zero-length author query needs separate inspection')
                path=np.linspace(endpoints[0],endpoints[1],max(2,int(np.ceil(length))+1))
                strict,relaxed=[reference.evaluate(path,radius=r) for r in (4.,8.)]
                y4=bool(strict['graph_supported_proxy']);y8=bool(relaxed['graph_supported_proxy']);assert not y4 or y8
                matrix4[int(bfs),int(y4)]+=1;matrix8[int(bfs),int(y8)]+=1
                row={'source':source,'stem':patch['stem'],'first':first,'last':last,'bfs_label':int(bfs),
                     'corridor4':int(y4),'corridor8':int(y8),'length_m':length}
                all_rows.append(row)
                name='bfs_positive_corridor_negative' if bfs and not y4 else 'bfs_negative_corridor_positive' if not bfs and y4 else None
                if name and len(examples[name])<5:
                    examples[name].append({**row,'endpoints_rc_m':endpoints.tolist(),'strict_result':strict,'relaxed_result':relaxed})
        record={'source':source,'patches':sum(p['source']==source for p in selection),'raw_sampled_directed_queries':raw_count,
                'unique_directed_queries_within_patch':unique_count,'reverse_label_disagreements':asymmetry,
                'matrix4_bfs_rows_corridor_columns':matrix4.tolist(),'matrix8_bfs_rows_corridor_columns':matrix8.tolist(),
                'seconds':time.monotonic()-begin}
        records.append(record);print(json.dumps(record),flush=True)
        if source_index==2 and any(r['seconds']/max(r['unique_directed_queries_within_patch'],1)>.1 for r in records):break
    local=Path('runs/samroad_gt_query_semantics/queries.csv')
    with local.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    raw=local.read_bytes();(out/'queries.csv.gz').write_bytes(gzip.compress(raw,compresslevel=9,mtime=0))
    report={'scope':'Selection-cohort label semantics only, identical fixed GT query endpoints; no model inference or new fit',
            'source_count':len(records),'records':records,'matrix4_bfs_rows_corridor_columns':np.sum([r['matrix4_bfs_rows_corridor_columns'] for r in records],axis=0).tolist(),
            'matrix8_bfs_rows_corridor_columns':np.sum([r['matrix8_bfs_rows_corridor_columns'] for r in records],axis=0).tolist(),
            'examples':examples,'raw_csv_sha256':hashlib.sha256(raw).hexdigest(),'wall_seconds':time.monotonic()-start,
            'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-08_samroad_gt_query_semantics_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'sources':len(records),'matrix4':report['matrix4_bfs_rows_corridor_columns'],'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()

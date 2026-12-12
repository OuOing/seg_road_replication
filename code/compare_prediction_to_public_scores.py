"""Compare new NPZ edge scores against public rows, without private old NPZ/GT."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np


def compare(baseline,alternate,tile_id,results):
    source='ood_'+str(tile_id);results=Path(results)
    with gzip.open(results/'candidates.csv.gz','rt',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['source']==source]
    if not rows:raise ValueError('Tile is not in the frozen public score population')
    expected={tuple(map(int,(r['first'],r['last']))):r for r in rows}
    if len(expected)!=len(rows):raise ValueError('Duplicate public query')
    errors=[]
    for file,name in [(baseline,'score_max'),(alternate,'native_path')]:
        with np.load(file,allow_pickle=False) as z:
            edges,scores=z['query_edges'],z['edge_scores']
            if name=='score_max':nodes=len(z['points_rc']);accepted={tuple(sorted(map(int,e))) for e in z['accepted_undirected_edges']}
        grouped={}
        for edge,value in zip(edges,scores):
            key=tuple(sorted(map(int,edge)));grouped[key]=max(grouped.get(key,-np.inf),float(value))
        if grouped.keys()!=expected.keys():raise ValueError('Prediction/public candidate IDs differ')
        for key,value in grouped.items():
            error=abs(value-float(expected[key][name]));errors.append(error)
            if error!=0:raise ValueError(f'Frozen score differs for {source}/{key}/{name}')
        if name=='score_max':assert {key for key,value in grouped.items() if value>.5}==accepted
    summary=json.loads((results/'summary.json').read_text());record=next(r for r in summary['records'] if r['source']==source)
    assert nodes==record['nodes'] and len(accepted)==record['baseline_edges']
    return {'all_passed':True,'source':source,'public_queries_compared':len(rows),'score_values_compared':len(errors),
            'nodes':nodes,'baseline_edges':len(accepted),'maximum_absolute_score_error':max(errors),
            'scope':'New edge scores against public frozen score rows; no GT event recomputation or private original NPZ required'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--baseline',type=Path,required=True);parser.add_argument('--alternate',type=Path,required=True);parser.add_argument('--tile-id',type=int,default=0)
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'experiments/results/2026-12-11/ood_holdout');parser.add_argument('--out',type=Path)
    args=parser.parse_args();report=compare(args.baseline,args.alternate,args.tile_id,args.results)
    if args.out:
        if args.out.exists():raise FileExistsError('Existing public prediction comparison')
        args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':main()

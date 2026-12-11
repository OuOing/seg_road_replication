import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import time
import numpy as np


def read(file):
    with gzip.open(file,'rt',newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))


def main():
    start=time.monotonic();root=Path('experiments/results/2026-12-11');out=root/'lightweight_replay';out.mkdir(exist_ok=True)
    if (out/'manifest.json').exists():raise FileExistsError('Existing replay bundle')
    sources={};paths=[];inputs={}
    for role,folder in ((False,'single_bridge'),(True,'single_bridge_roleout')):
        input_file=root/folder/'candidates.csv.gz';rows=read(input_file);inputs[folder]=hashlib.sha256(input_file.read_bytes()).hexdigest()
        manifest=Path('experiments/results/2026-12-08')/('alignment_roleout' if role else 'samroad_fit_cohort')/'summary.json'
        for meta in json.loads(manifest.read_text())['records']:
            if time.monotonic()-start>120:raise TimeoutError('Two-minute export budget')
            source=meta['source'];file=Path(f'runs/alignment_roleout/{source}/baseline.npz' if role else f'runs/samroad_fit_cohort/{source}/prediction.npz');sha=meta['baseline_sha256' if role else 'cache_sha256']
            assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==sha
            with np.load(file,allow_pickle=False) as bundle:points=bundle['points_rc']*np.asarray(meta['actual_gsd_yx']);edges=bundle['accepted_undirected_edges']
            scale=np.asarray(meta['actual_gsd_yx']);h,w=meta['model_hw'];gt_file=Path(f'data/wildroad_train/graphs_json/{source}.json')
            record={'source':source,'cohort':'roleout11' if role else 'development14','points_rc_m':points.tolist(),'edges':edges.tolist(),
                'covered_bounds_rc_m':[64*scale[0],64*scale[1],(h-64)*scale[0],(w-64)*scale[1]],'gt_json_sha256':hashlib.sha256(gt_file.read_bytes()).hexdigest(),'parent_cache_sha256':sha}
            roundtrip=json.loads(json.dumps(record));assert np.array_equal(np.asarray(roundtrip['points_rc_m']),points) and np.array_equal(np.asarray(roundtrip['edges']),edges)
            sources[source]=record
            for row in [r for r in rows if r['source']==source]:
                a,b=int(row['first']),int(row['last']);length=float(np.linalg.norm(points[a]-points[b]));assert np.isclose(length,float(row['length_m']),atol=1e-9,rtol=1e-12)
                paths.append({'source':source,'first':a,'last':b,'first_row_m':points[a,0],'first_col_m':points[a,1],'last_row_m':points[b,0],'last_col_m':points[b,1],'length_m':length,
                    'observable':row['observable'],'beneficial_strict':row['beneficial_strict'],'label4':row['label4'],'label8':row['label8']})
    assert len(sources)==25 and len(paths)==3546
    bundle={'coordinate_order':'row,column','units':'meters','matching':'four-meter node-first edge-fallback, original GT node controls only','sources':sources}
    data=json.dumps(bundle,separators=(',',':')).encode();(out/'predicted_graphs.json.gz').write_bytes(gzip.compress(data,mtime=0));stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(paths[0]));writer.writeheader();writer.writerows(paths)
    (out/'candidate_endpoints.csv.gz').write_bytes(gzip.compress(stream.getvalue().encode(),mtime=0))
    files={file.name:{'bytes':file.stat().st_size,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()} for file in out.iterdir() if file.is_file()};assert sum(r['bytes'] for r in files.values())<2_000_000
    report={'scope':'Lightweight predicted graphs and candidate endpoints only; original GT required separately, no image or checkpoint needed for functional replay',
        'sources':len(sources),'candidates':len(paths),'input_tables_sha256':inputs,'files':files,'wall_seconds':time.monotonic()-start,
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_lightweight_replay_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()

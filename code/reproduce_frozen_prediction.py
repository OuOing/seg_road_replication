"""Reproduce one viewed frozen tile in a new local workspace, without GT."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def worker(workspace,original):
    import os
    import site
    allowed=[Path(p).resolve() for p in site.getsitepackages() if Path(p).name.lower()=='site-packages']
    def guard(event,args):
        if event in ('socket.connect','socket.getaddrinfo'):raise PermissionError('REPLAY_GUARD: networking blocked')
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve()
            if p.is_relative_to(original) and not p.is_relative_to(workspace) and not any(p.is_relative_to(s) for s in allowed):
                raise PermissionError('REPLAY_GUARD: original repository read blocked')
    sys.addaudithook(guard);sys.dont_write_bytecode=True
    try:open(original/'README.md','rb')
    except PermissionError:pass
    else:raise RuntimeError('Original workspace protection is inactive')
    import copy
    import numpy as np
    from PIL import Image
    import torch
    from samroad_inference_adapter import load_author_model
    from paired_native_inference import infer_paired
    start=time.monotonic();torch.set_num_threads(2)
    def budget():
        if time.monotonic()-start>80:raise TimeoutError('Fixed tile compute budget')
    vendor_root=workspace/'runs/vendor/sam_road'
    if not vendor_root.exists():vendor_root=workspace/'vendor'
    model,config,_=load_author_model(vendor_root)
    model.load_state_dict(torch.load(workspace/'inputs/best.pt',map_location='cpu',weights_only=True)['state_dict'],strict=True)
    head=copy.deepcopy(model.topo_net);head.load_state_dict(torch.load(workspace/'inputs/native_path_best.pt',map_location='cpu',weights_only=True)['topo_state_dict'],strict=True)
    model.eval().to('cuda');head.eval().to('cuda');config.INFER_BATCH_SIZE=1
    rgb=np.asarray(Image.open(workspace/'inputs/region_0_sat.png').convert('RGB'));assert rgb.shape==(2048,2048,3)
    baseline,alternate,error=infer_paired(model,head,rgb,config,budget);assert error==0.
    np.savez_compressed(workspace/'outputs/baseline.npz',**baseline)
    np.savez_compressed(workspace/'outputs/alternate.npz',**alternate)
    print(json.dumps({'source':'ood_0','baseline_context_error':error,'nodes':len(baseline['points_rc']),'baseline_edges':len(baseline['accepted_undirected_edges']),
                      'seconds':time.monotonic()-start,'network_blocked':True,'original_repository_reads_blocked':True,'isolated_python_flag':bool(sys.flags.isolated)}))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',nargs=2,type=Path,metavar=('WORKSPACE','ORIGINAL'),help=argparse.SUPPRESS);parser.add_argument('--include-source-manifest',action='store_true',help=argparse.SUPPRESS);parser.add_argument('--complete-inference-layout',action='store_true',default=True);parser.add_argument('--public-scores-only',action='store_true',default=True);parser.add_argument('--strict-arrays',dest='public_scores_only',action='store_false',help='Also require private original NPZ and compare all arrays')
    args=parser.parse_args()
    if args.worker:worker(*[p.resolve() for p in args.worker]);return
    import numpy as np
    start=time.monotonic();root=Path(__file__).resolve().parents[1]
    required=['runs/model_delivery/restored/best.pt','runs/model_delivery/restored/native_path_best.pt','data/global_scale_ood_holdout/region_0_sat.png','runs/vendor/sam_road/model.py','.venv/metric-tools/rtree']
    if not args.public_scores_only:required+=['runs/ood_holdout/ood_0/baseline.npz','runs/ood_holdout/ood_0/alternate.npz']
    missing=[p for p in required if not (root/p).exists()]
    if missing:raise FileNotFoundError('Required reproduction inputs missing: '+', '.join(missing)+'; see manuscripts/model_and_data_delivery.md')
    if args.public_scores_only and not args.complete_inference_layout:raise ValueError('Public mode requires the complete inference layout')
    if args.public_scores_only:
        import os
        def block_private_cache(event,values):
            if event=='open' and values and isinstance(values[0],(str,bytes,os.PathLike)):
                p=Path(os.fsdecode(values[0])).resolve()
                if p.is_relative_to(root/'runs/ood_holdout'):raise PermissionError('Public replay cannot read private old prediction caches')
        sys.addaudithook(block_private_cache)
    include_manifest=args.include_source_manifest or args.complete_inference_layout
    suffix='_complete' if args.complete_inference_layout else ('_manifest' if include_manifest else '')
    if args.public_scores_only:suffix+='_public'
    output=root/('experiments/results/2026-12-12/isolated_prediction'+suffix);output.mkdir(exist_ok=True)
    if args.include_source_manifest and not args.complete_inference_layout:
        earlier=json.loads((root/'experiments/results/2026-12-12/isolated_prediction/failure.json').read_text());assert earlier['type']=='RuntimeError'
    if (output/'attempt.json').exists():raise FileExistsError('Retain original isolated prediction attempt')
    commit=subprocess.check_output(['git','-c','safe.directory=*','rev-parse','HEAD'],cwd=root).decode().strip()
    workspace=root/('runs/isolated_prediction_ood0'+suffix)
    if workspace.exists():raise FileExistsError('Existing independent prediction workspace')
    workspace.mkdir();(workspace/'inputs').mkdir();(workspace/'outputs').mkdir();(workspace/'code').mkdir()
    (output/'attempt.json').write_text(json.dumps({'source':'ood_0','source_commit':commit,'subprocess_budget_seconds':90,'total_budget_seconds':180,'workspace_cap_bytes':500_000_000,'ground_truth_used':False,'complete_inference_layout':args.complete_inference_layout},indent=2))
    inputs=[]
    def budget():
        if time.monotonic()-start>180:raise TimeoutError('Three-minute overall workspace reproduction budget')
    try:
        names=subprocess.check_output(['git','-c','safe.directory=*','ls-tree','-r','--name-only',commit,'--','code'],cwd=root).decode().splitlines()
        for relative in names:
            if not relative.endswith('.py'):continue
            budget();content=subprocess.check_output(['git','-c','safe.directory=*','show',commit+':'+relative],cwd=root)
            target=workspace/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
        shutil.copyfile(__file__,workspace/'code/reproduce_frozen_prediction.py')
        if include_manifest:
            relative='experiments/results/2026-12-08/samroad_assets/source_manifest.json'
            content=subprocess.check_output(['git','-c','safe.directory=*','show',commit+':'+relative],cwd=root)
            target=workspace/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
        vendor=json.loads((root/'experiments/results/2026-12-08/samroad_assets/source_manifest.json').read_text())
        for item in vendor['entries']:
            source=root/'runs/vendor/sam_road'/item['path'];assert sha(source)==item['sha256']
            vendor_target=workspace/'runs/vendor/sam_road' if args.complete_inference_layout else workspace/'vendor'
            target=vendor_target/item['path'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        extension_files=[]
        if args.complete_inference_layout:
            extension=root/'.venv/metric-tools/rtree'
            if not extension.is_dir():raise FileNotFoundError('Pinned inference rtree package is required')
            for directory in sorted((root/'.venv/metric-tools').iterdir()):
                if not directory.is_dir() or 'rtree' not in directory.name.lower():continue
                target=workspace/'.venv/metric-tools'/directory.name;shutil.copytree(directory,target)
                extension_files += [{'file':str(p.relative_to(workspace)).replace('\\','/'),'sha256':sha(p)} for p in target.rglob('*') if p.is_file()]
        model=json.loads((root/'experiments/results/2026-12-12/model_delivery/validation.json').read_text());assert model['all_passed']
        frozen=json.loads((root/'experiments/results/2026-12-11/ood_holdout/predictions_frozen.json').read_text())
        reference=next(r for r in frozen['records'] if r['tile_id']==0)
        for source,name,expected in [
            (root/'runs/model_delivery/restored/best.pt','best.pt',model['frozen_identities']['target_sha256']),
            (root/'runs/model_delivery/restored/native_path_best.pt','native_path_best.pt',model['frozen_identities']['head_sha256']),
            (root/'data/global_scale_ood_holdout/region_0_sat.png','region_0_sat.png',reference['image_sha256'])]:
            budget();assert sha(source)==expected;target=workspace/'inputs'/name;shutil.copyfile(source,target);assert sha(target)==expected
            inputs.append({'file':name,'sha256':expected,'bytes':target.stat().st_size})
        (workspace/'input_manifest.json').write_text(json.dumps({'source_commit':commit,'orchestrator_sha256':sha(Path(__file__)),'inputs':inputs,'vendor_files':vendor['entries'],'explicit_inference_extension_files':extension_files},indent=2))
        launcher="import sys,runpy;sys.path.insert(0,sys.argv[1]);sys.argv=[sys.argv[2],'--worker',sys.argv[3],sys.argv[4]];runpy.run_path(sys.argv[0],run_name='__main__')"
        command=[sys.executable,'-I','-c',launcher,str(workspace/'code'),str(workspace/'code/reproduce_frozen_prediction.py'),str(workspace),str(root)]
        with (workspace/'worker.log').open('wb') as log:
            result=subprocess.run(command,cwd=workspace,stdout=log,stderr=subprocess.STDOUT,timeout=min(90,180-(time.monotonic()-start)))
        if result.returncode:raise RuntimeError('Isolated inference failed; see retained worker.log')
        replay=json.loads((workspace/'worker.log').read_text().splitlines()[-1]);assert replay['isolated_python_flag']
        comparisons=[];public_comparison=None
        private_pairs=[] if args.public_scores_only else [('baseline.npz','baseline_sha256'),('alternate.npz','alternate_sha256')]
        for filename,key in private_pairs:
            original_cache=root/'runs/ood_holdout/ood_0'/filename;assert sha(original_cache)==reference[key]
            with np.load(original_cache,allow_pickle=False) as previous,np.load(workspace/'outputs'/filename,allow_pickle=False) as current:
                assert set(previous.files)==set(current.files)
                for name in previous.files:
                    a,b=previous[name],current[name]
                    if a.dtype!=b.dtype or a.shape!=b.shape or not np.array_equal(a,b,equal_nan=True):raise ValueError(f'Prediction array differs: {filename}/{name}')
                    comparisons.append({'cache':filename,'array':name,'dtype':str(a.dtype),'shape':list(a.shape),'exact_equal':True})
        if args.public_scores_only:
            from compare_prediction_to_public_scores import compare
            public_comparison=compare(workspace/'outputs/baseline.npz',workspace/'outputs/alternate.npz',0,root/'experiments/results/2026-12-11/ood_holdout')
        size=sum(p.stat().st_size for p in workspace.rglob('*') if p.is_file())
        if size>500_000_000:raise ValueError('Independent workspace size cap exceeded')
        budget();report={'all_passed':True,'source':'ood_0','source_commit':commit,'input_manifest':inputs,'worker':replay,
            'array_comparisons':comparisons,'array_count':len(comparisons),'all_values_exactly_equal':True if comparisons else None,'public_score_comparison':public_comparison,
            'private_old_prediction_reads_blocked':args.public_scores_only,'gt_accessed':False,'network_bytes_downloaded':0,
            'workspace_bytes':size,'vendor_files_checked':len(vendor['entries']),'explicit_inference_extension_files':len(extension_files),'wall_seconds':time.monotonic()-start,
            'scope':'Single viewed tile local engineering replay; new process/workspace with restored models, same installed libraries/GPU; not a new machine, fresh test or full benchmark'}
        (output/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('array_comparisons','input_manifest')}))
    except Exception as error:
        (output/'failure.json').write_text(json.dumps({'type':type(error).__name__,'reason':str(error),'wall_seconds':time.monotonic()-start},indent=2));raise


if __name__=='__main__':main()

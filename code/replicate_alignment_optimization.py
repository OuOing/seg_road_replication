"""Run both predeclared optimization seeds without best-seed selection."""
import gc
import json
from pathlib import Path
import time

import torch

from train_target_alignment_pilot import main as train


def main():
    begin=time.monotonic();folder=Path('experiments/results/2026-12-08/optimization_replication');folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():raise FileExistsError('Existing seed replication')
    results=[]
    for seed in (20261209,20261210):
        if time.monotonic()-begin>720:raise TimeoutError('Twelve-minute two-seed budget')
        output=folder/str(seed);output.mkdir(parents=True,exist_ok=True)
        try:
            train(seed=seed,reuse_corpus=True,run_root=f'runs/optimization_replication/{seed}',out_root=str(output),budget_seconds=360,
                  plan_file='experiments/2026-12-08_optimization_seed_replication_plan.md')
        except Exception as error:
            (output/'failure.json').write_text(json.dumps({'error_type':type(error).__name__,'message':str(error)},indent=2));raise
        summary=json.loads((output/'summary.json').read_text());results.append({'seed':seed,'best_epochs':summary['best_epochs'],'best':summary['best'],
            'native_path_expansion_gate_passed':summary['native_path_expansion_gate_passed'],'complete_two_epochs':len(summary['history'])==2})
        gc.collect();torch.cuda.empty_cache()
    report={'scope':'Two additional optimization seeds, fixed training corpus/initialization; no best-seed choice','seeds':results,
            'all_two_epochs_completed':all(r['complete_two_epochs'] for r in results),'wall_seconds':time.monotonic()-begin}
    (folder/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({'completed':True,'seeds':[r['seed'] for r in results],'seconds':report['wall_seconds']}),flush=True)


if __name__=='__main__':main()

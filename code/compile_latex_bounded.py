"""One bounded compilation attempt using an existing proxy and local cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--warm-cache',action='store_true');args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];suffix='_warm' if args.warm_cache else ''
    out=root/('experiments/results/2026-12-12/latex_compile'+suffix);out.mkdir(exist_ok=True)
    run=root/('runs/latex_attempt_20261212'+suffix);cache=root/'runs/latex_bundle_cache';run.mkdir(exist_ok=True);cache.mkdir(exist_ok=True)
    if args.warm_cache:
        prior=json.loads((root/'experiments/results/2026-12-12/latex_compile/result.json').read_text())
        assert prior['status']=='hard_process_timeout' and prior['cache_bytes']>0
    if (out/'attempt.json').exists():raise FileExistsError('Retain first attempt; a new route needs a documented amendment')
    exe=shutil.which('tectonic');assert exe
    source=root/'manuscripts/event_semantics_draft.tex';start=time.monotonic();limit=180
    command=[exe,'--untrusted','--keep-logs','--keep-intermediates','--outdir',str(run),str(source)]
    environment=os.environ.copy();environment.update(TECTONIC_CACHE_DIR=str(cache),HTTPS_PROXY='http://127.0.0.1:10090',HTTP_PROXY='http://127.0.0.1:10090')
    record={'tex_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'budget_seconds':limit,'cache_cap_bytes':150_000_000,'existing_executable':exe,'cache':str(cache.relative_to(root)),'proxy':'existing local system proxy; per-process environment only'}
    (out/'attempt.json').write_text(json.dumps(record,indent=2))
    status=None
    with (run/'process.log').open('wb') as log:
        process=subprocess.Popen(command,cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                time.sleep(.25)
                if time.monotonic()-start>limit:status='hard_process_timeout';break
                if sum(p.stat().st_size for p in cache.rglob('*') if p.is_file())>150_000_000:status='cache_cap_exceeded';break
            if status:process.kill();process.wait(timeout=5)
        finally:
            if process.poll() is None:process.kill();process.wait(timeout=5)
    pdf=run/'event_semantics_draft.pdf'
    result={**record,'status':status or ('completed' if process.returncode==0 and pdf.exists() else 'compile_failed'),
        'exit_code':process.returncode,'wall_seconds':time.monotonic()-start,'cache_bytes':sum(p.stat().st_size for p in cache.rglob('*') if p.is_file()),
        'log_tail':(run/'process.log').read_text(encoding='utf-8',errors='replace')[-1800:],
        'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest() if pdf.exists() else None,'pdf_path':str(pdf.relative_to(root)) if pdf.exists() else None}
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    if result['status']!='completed':raise SystemExit(1)


if __name__=='__main__':main()

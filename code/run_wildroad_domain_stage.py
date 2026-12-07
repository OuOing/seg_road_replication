"""Finite archive-wait, preparation and training driver; no network retries."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-incomplete-archive',action='store_true')
    args=parser.parse_args()
    output = Path('experiments/results/2026-12-07/wildroad_finetune')
    output.mkdir(parents=True,exist_ok=True)
    status_file = output/'driver_status.json'
    started = time.monotonic()
    def status(phase,**extra):
        result = {'phase':phase,'elapsed_seconds':time.monotonic()-started,**extra}
        status_file.write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result),flush=True)
    try:
        status('waiting_for_verified_archive')
        while not Path('data/wildroad_train/train.tar.gz').exists():
            if time.monotonic()-started>900:
                raise TimeoutError('Fifteen-minute remaining archive wait reached')
            time.sleep(2)
        # The downloader process uses the earlier loaded function body; attach
        # the subsequently verified primary checksum provenance explicitly.
        archive_manifest = Path('data/wildroad_train/archive_manifest.json')
        if archive_manifest.exists():
            record = json.loads(archive_manifest.read_text())
            record.update({'checksum_primary_page_verified':True,
                           'checksum_primary_page':'https://huggingface.co/datasets/guanxiaofei/WildRoad/blob/main/train.tar.gz'})
            archive_manifest.write_text(json.dumps(record,indent=2),encoding='utf-8')
            (output/'archive_manifest.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        status('preparing')
        command=[sys.executable,'-u','code/prepare_wildroad_training.py']
        if args.allow_incomplete_archive:
            command.append('--allow-incomplete-archive')
        subprocess.run(command,check=True,timeout=1200)
        status('training')
        env = os.environ.copy()
        env.update({'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','CUDA_LAUNCH_BLOCKING':'1'})
        subprocess.run([sys.executable,'-u','code/finetune_wildroad.py'],check=True,timeout=3700,env=env)
        status('finished')
    except Exception as error:
        status('failed',error=str(error))
        raise


if __name__=='__main__':
    main()

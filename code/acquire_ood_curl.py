"""Pinned image-first acquisition through a verified existing local proxy."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import threading
import time

from download_deadline import arm_download_deadline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('images','graphs'), required=True)
    phase = parser.parse_args().phase
    out = Path('experiments/results/2026-12-11/ood_holdout')
    audit = Path('experiments/results/2026-12-12/alternate_transport');audit.mkdir(parents=True,exist_ok=True)
    protocol_file = out/'protocol.json'
    protocol = json.loads(protocol_file.read_text())
    protocol_sha = hashlib.sha256(protocol_file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    if (out/(phase+'_acquired.json')).exists() or (audit/(phase+'_attempt.json')).exists():
        raise FileExistsError('Preserve completed or previously attempted acquisition')
    if phase == 'graphs':
        frozen = json.loads((out/'predictions_frozen.json').read_text())
        assert frozen['protocol_sha256_lf'] == protocol_sha
        assert len(frozen['records'])==13 and {r['tile_id'] for r in frozen['records']}==set(protocol['sample_ids'])
        for record in frozen['records']:
            for file,key in [('baseline.npz','baseline_sha256'),('alternate.npz','alternate_sha256')]:
                assert hashlib.sha256((Path('runs/ood_holdout')/record['source']/file).read_bytes()).hexdigest()==record[key]
    root=Path('data/global_scale_ood_holdout');root.mkdir(exist_ok=True)
    records=[];live=set();lock=threading.Lock();started=time.monotonic()
    limit=240 if phase=='images' else 60
    def stop_records():
        with lock:
            for process in list(live):
                if process.poll() is None: process.kill()
        return list(records)
    timer=arm_download_deadline(audit,phase,limit,stop_records)
    (audit/(phase+'_attempt.json')).write_text(json.dumps({'transport':'curl via existing system-configured local proxy','protocol_sha256_lf':protocol_sha,'phase':phase,'budget_seconds':limit},indent=2))
    entries=[r['image' if phase=='images' else 'graph'] for r in protocol['samples']]
    assert len(entries)==13 and sum(e['size'] for e in entries)<150_000_000
    def fetch(entry):
        if time.monotonic()-started>=limit:raise TimeoutError('Acquisition launch deadline')
        relative=PurePosixPath(entry['path']);assert relative.parts[0]=='out_of_domain' and '..' not in relative.parts
        file=root/relative.name
        if file.exists():
            assert file.stat().st_size==entry['size'] and hashlib.sha256(file.read_bytes()).hexdigest()==entry['sha256']
            return {'file':str(file),'sha256':entry['sha256'],'bytes':entry['size'],'reused_verified':True}
        partial=file.with_suffix(file.suffix+'.part')
        if partial.exists():raise FileExistsError('Partial download requires explicit reviewed resume')
        url=f'https://huggingface.co/datasets/gaetanbahl/Global-Scale-Road-Dataset/resolve/{protocol["revision"]}/{entry["path"]}'
        command=['curl.exe','--proxy','http://127.0.0.1:10090','-4','--fail','--location','--connect-timeout','5',
                 '--max-time','30','--max-redirs','5','--proto','=https','--silent','--show-error',
                 '--max-filesize',str(entry['size']),'--output',str(partial),url]
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        with lock:live.add(process)
        try:
            stdout,stderr=process.communicate(timeout=min(35,max(1,limit-(time.monotonic()-started))))
            if process.returncode:raise RuntimeError(f'curl status {process.returncode} for {relative.name}: '+stderr.decode(errors='replace')[:300])
        except BaseException:
            if process.poll() is None:process.kill();process.communicate()
            raise
        finally:
            with lock:live.discard(process)
        assert partial.stat().st_size==entry['size'] and hashlib.sha256(partial.read_bytes()).hexdigest()==entry['sha256']
        partial.replace(file)
        return {'file':str(file),'sha256':entry['sha256'],'bytes':entry['size'],'reused_verified':False}
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(fetch,entry) for entry in entries]
            for future in as_completed(futures):
                record=future.result();records.append(record)
                print(json.dumps({'phase':phase,'verified':len(records),'file':Path(record['file']).name}),flush=True)
        assert len(records)==13
        report={'phase':phase,'records':records,'wall_seconds':time.monotonic()-started,
                'protocol_sha256_lf':protocol_sha,'transport':'curl through existing local proxy; publisher bytes and SHA verified'}
        (out/(phase+'_acquired.json')).write_text(json.dumps(report,indent=2))
        (audit/(phase+'_success.json')).write_text(json.dumps(report,indent=2))
    finally:
        timer.cancel();stop_records()


if __name__=='__main__':main()

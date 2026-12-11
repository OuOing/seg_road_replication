"""Bounded, hash-verified image-first acquisition of a preselected holdout."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path,PurePosixPath
import time
import urllib.request
from download_deadline import arm_download_deadline


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=('images','graphs'),required=True);args=parser.parse_args()
    out=Path('experiments/results/2026-12-11/ood_holdout');protocol=json.loads((out/'protocol.json').read_text());root=Path('data/global_scale_ood_holdout');root.mkdir(exist_ok=True)
    if args.phase=='graphs':
        frozen=json.loads((out/'predictions_frozen.json').read_text());assert len(frozen['records'])==13 and {int(r['tile_id']) for r in frozen['records']}==set(protocol['sample_ids'])
    start=time.monotonic();limit=240 if args.phase=='images' else 60;deadline=start+limit;kind='image' if args.phase=='images' else 'graph';entries=[r[kind] for r in protocol['samples']]
    assert sum(r['size'] for r in entries)<150_000_000
    records=[];timer=arm_download_deadline(out,args.phase,limit,lambda:list(records))
    def fetch(entry):
        if time.monotonic()>deadline:raise TimeoutError('No new requests after the acquisition deadline')
        relative=PurePosixPath(entry['path']);assert relative.parts[0]=='out_of_domain' and '..' not in relative.parts
        file=root/relative.name;sha=entry['sha256'];size=entry['size']
        if file.exists():
            assert file.stat().st_size==size and hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==sha
            return {'file':str(file),'sha256':sha,'bytes':size,'reused_verified':True}
        partial=file.with_suffix(file.suffix+'.part');offset=partial.stat().st_size if partial.exists() else 0
        if offset>size:raise ValueError('Partial asset exceeds publisher size')
        url=f'https://hf-mirror.com/datasets/gaetanbahl/Global-Scale-Road-Dataset/resolve/{protocol["revision"]}/{entry["path"]}'
        headers={'User-Agent':'Mozilla/5.0'}
        if offset:headers['Range']=f'bytes={offset}-'
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(urllib.request.Request(url,headers=headers),timeout=30) as response:
            append=offset>0 and response.status==206
            with partial.open('ab' if append else 'wb') as output:
                while True:
                    if time.monotonic()>deadline:raise TimeoutError('Frozen acquisition deadline exceeded')
                    block=response.read(1024*1024)
                    if not block:break
                    output.write(block)
                    if output.tell()>size:raise ValueError('Response exceeds publisher asset size')
        assert partial.stat().st_size==size and hashlib.file_digest(partial.open('rb'),'sha256').hexdigest()==sha
        partial.replace(file);return {'file':str(file),'sha256':sha,'bytes':size,'reused_verified':False}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(fetch,e) for e in entries]
        for future in as_completed(futures):
            record=future.result();records.append(record);print(json.dumps(record),flush=True)
    assert len(records)==13
    timer.cancel()
    report={'phase':args.phase,'records':records,'wall_seconds':time.monotonic()-start,'protocol_sha256_lf':hashlib.sha256((out/'protocol.json').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/(args.phase+'_acquired.json')).write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()

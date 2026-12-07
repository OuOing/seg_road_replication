"""Bounded public-mirror download of a pinned raw training archive.

No authentication is sent. The fixed SHA256 also matches the publisher's
HuggingFace file page, checked through the research browser before extraction.
"""

import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request


REVISION = '0aec5ce421b833e62e0df0079e297e31cc757d8e'
SIZE = 2120406123
SHA256 = '1924960242e72640b6e27f796c73a872b22e1b36f228423a36641bbc1718c433'
URL = f'https://hf-mirror.com/datasets/guanxiaofei/WildRoad/resolve/{REVISION}/train.tar.gz?download=true'


def main():
    root = Path('data/wildroad_train')
    root.mkdir(exist_ok=True)
    final = root/'train.tar.gz'
    partial = root/'train.tar.gz.part'
    progress = root/'download_progress.json'
    if final.exists():
        assert final.stat().st_size == SIZE
        assert hashlib.file_digest(final.open('rb'),'sha256').hexdigest() == SHA256
        print('Existing verified archive; no download needed',flush=True)
        return
    started = time.monotonic()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    received = 0
    for attempt in range(1,4):
        if time.monotonic()-started > 1200:
            break
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == SIZE:
            break
        if offset > SIZE:
            raise ValueError('Partial file larger than expected archive')
        request = urllib.request.Request(URL,headers={'Range':f'bytes={offset}-{SIZE-1}',
                                                       'User-Agent':'road-reliability-research/1.0'})
        try:
            with opener.open(request,timeout=30) as response:
                content_range = response.headers.get('Content-Range','')
                match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',content_range)
                if response.status == 206:
                    if not match or int(match[1]) != offset or int(match[3]) != SIZE:
                        raise ValueError('Unexpected partial-response range')
                elif response.status != 200 or offset:
                    raise ValueError('Server did not honor required resume range')
                last_notice = time.monotonic()
                with partial.open('ab') as stream:
                    while True:
                        block = response.read(2**20)
                        if not block:
                            break
                        received += len(block)
                        if received > 3_000_000_000 or time.monotonic()-started > 1200:
                            raise TimeoutError('Declared transfer budget exceeded')
                        if stream.tell()+len(block) > SIZE:
                            raise ValueError('Response exceeds pinned archive size')
                        stream.write(block)
                        if time.monotonic()-last_notice >= 10:
                            record={'bytes':stream.tell(),'expected_bytes':SIZE,'attempt':attempt,
                                    'seconds':round(time.monotonic()-started,2),'complete':False}
                            progress.write_text(json.dumps(record),encoding='utf-8')
                            print(json.dumps(record),flush=True)
                            last_notice = time.monotonic()
        except Exception as error:
            print(json.dumps({'attempt':attempt,'error':str(error),'retained_bytes':partial.stat().st_size if partial.exists() else 0}),flush=True)
    if not partial.exists() or partial.stat().st_size != SIZE:
        raise RuntimeError('Archive incomplete after bounded attempts; partial retained')
    with partial.open('rb') as stream:
        actual = hashlib.file_digest(stream,'sha256').hexdigest()
    if actual != SHA256:
        raise ValueError(f'Archive SHA256 mismatch: {actual}')
    partial.replace(final)
    manifest={'revision':REVISION,'archive_bytes':SIZE,'archive_sha256':actual,'transport_url':URL,
              'primary_url':URL.replace('hf-mirror.com','huggingface.co'),
              'checksum_provenance':'Pinned mirror LFS metadata and independently inspected publisher HuggingFace file page agree',
              'checksum_source':'https://huggingface.co/datasets/guanxiaofei/WildRoad/blob/main/train.tar.gz',
              'seconds':time.monotonic()-started,'new_transfer_bytes':received,'complete':True}
    (root/'archive_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    progress.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest),flush=True)


if __name__ == '__main__':
    main()

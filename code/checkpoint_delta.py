"""Byte-exact checkpoint delivery by reusing verified stored ZIP payloads.

This is a standard-library delivery utility, not a learned model or training step.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import time
import zipfile


FROZEN = {
    'base_sha256': 'f1369a067d3cf3126324457fb80e499a74ea126dc23df94eef502e7c1fe51445',
    'target_sha256': '4967d7b7a05463f0bbe4273af2c3403258c882aa31be21d9ff78385dfc6f61b9',
    'head_sha256': 'be9c168064aa984dc793e0831a123975c2cacefc8fa2250a5f03cea7161b8500',
}


def sha(path, check=lambda: None):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):check();h.update(chunk)
    return h.hexdigest()


def payload_offset(stream, info):
    stream.seek(info.header_offset);header=stream.read(30)
    if len(header)!=30 or header[:4]!=b'PK\x03\x04':raise ValueError('Invalid ZIP local header')
    name,extra=struct.unpack_from('<HH',header,26)
    if info.compress_type!=zipfile.ZIP_STORED or info.flag_bits&1:raise ValueError('Only unencrypted stored checkpoint payloads are supported')
    return info.header_offset+30+name+extra


def create_delta(base,target,head,output,expected,check=lambda:None,cap=100_000_000):
    base,target,head,output=map(Path,(base,target,head,output))
    if output.exists() or output.with_suffix(output.suffix+'.part').exists():raise FileExistsError('Existing delta or partial delta')
    for file,key in ((base,'base_sha256'),(target,'target_sha256'),(head,'head_sha256')):
        if sha(file,check)!=expected[key]:raise ValueError(f'Wrong frozen input: {key}')
    if target.stat().st_size>500_000_000 or head.stat().st_size>50_000_000:raise ValueError('Target checkpoint size cap')
    output.parent.mkdir(parents=True,exist_ok=True);partial=output.with_suffix(output.suffix+'.part')
    lookup={};hash_cache={};parts=[];reused=0;literal_bytes=0
    with zipfile.ZipFile(base) as source_zip,zipfile.ZipFile(target) as target_zip,base.open('rb') as source,target.open('rb') as wanted,zipfile.ZipFile(partial,'x',compression=zipfile.ZIP_DEFLATED) as package:
        for info in source_zip.infolist():
            if info.is_dir() or info.compress_type!=zipfile.ZIP_STORED:continue
            lookup.setdefault((info.file_size,info.CRC),[]).append(info)
        def literal(data):
            nonlocal literal_bytes
            if not data:return
            name=f'literal/{len(parts):06}.bin';package.writestr(name,data)
            parts.append({'kind':'literal','entry':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()});literal_bytes+=len(data)
            if partial.stat().st_size>cap:raise ValueError('Delta package cap exceeded')
        cursor=0
        for info in sorted(target_zip.infolist(),key=lambda x:x.header_offset):
            check();offset=payload_offset(wanted,info)
            if offset<cursor:raise ValueError('Overlapping target payloads')
            wanted.seek(cursor);literal(wanted.read(offset-cursor))
            data=wanted.read(info.file_size)
            if len(data)!=info.file_size:raise ValueError('Truncated target storage')
            digest=hashlib.sha256(data).hexdigest();match=None
            for candidate in lookup.get((len(data),info.CRC),[]):
                start=payload_offset(source,candidate)
                if start not in hash_cache:
                    source.seek(start);blob=source.read(candidate.file_size)
                    if len(blob)!=candidate.file_size:raise ValueError('Truncated source storage')
                    hash_cache[start]=hashlib.sha256(blob).hexdigest()
                if hash_cache[start]==digest:match=start;break
            if match is None:literal(data)
            elif data:
                parts.append({'kind':'copy','offset':match,'bytes':len(data),'sha256':digest});reused+=len(data)
            cursor=offset+len(data)
        wanted.seek(cursor);literal(wanted.read())
        package.write(head,'head.bin')
        recipe={'format':1,**expected,'base_bytes':base.stat().st_size,'target_bytes':target.stat().st_size,'head_bytes':head.stat().st_size,
                'parts':parts,'reused_payload_bytes':reused,'literal_target_bytes':literal_bytes,
                'semantics':'Exact target checkpoint bytes; CRC and size only retrieve candidates; SHA256 verifies every copy'}
        package.writestr('recipe.json',json.dumps(recipe,separators=(',',':')).encode())
    check()
    if partial.stat().st_size>cap:raise ValueError('Delta package cap exceeded')
    partial.replace(output)
    return {'package_bytes':output.stat().st_size,'package_sha256':sha(output,check),'target_bytes':target.stat().st_size,
            'head_bytes':head.stat().st_size,'reused_payload_bytes':reused,'literal_target_bytes':literal_bytes,'parts':len(parts)}


def restore_delta(base,package,output,expected,package_sha256,check=lambda:None):
    base,package,output=map(Path,(base,package,output))
    if output.exists():raise FileExistsError('Do not replace restored checkpoints')
    if sha(package,check)!=package_sha256:raise ValueError('Delta package SHA256 differs')
    if sha(base,check)!=expected['base_sha256']:raise ValueError('Wrong base checkpoint SHA256')
    with zipfile.ZipFile(package) as archive,base.open('rb') as source:
        recipe=json.loads(archive.read('recipe.json'))
        if recipe['format']!=1 or any(recipe[k]!=v for k,v in expected.items()):raise ValueError('Frozen model identities differ')
        if recipe['base_bytes']!=base.stat().st_size or not 0<recipe['target_bytes']<=500_000_000 or not 0<recipe['head_bytes']<=50_000_000:raise ValueError('Invalid declared checkpoint sizes')
        names={'recipe.json','head.bin'}
        for part in recipe['parts']:
            if part['kind']=='literal':
                if not re.fullmatch(r'literal/\d{6}\.bin',part['entry']):raise ValueError('Invalid literal name')
                names.add(part['entry'])
            elif part['kind']!='copy':raise ValueError('Unknown recipe operation')
        if len(archive.namelist())!=len(names) or set(archive.namelist())!=names:raise ValueError('Unexpected or duplicate package entries')
        output.mkdir(parents=True)
        target=output/'best.pt.part';head=output/'native_path_best.pt.part';written=0
        with target.open('xb') as destination:
            for part in recipe['parts']:
                check();n=part['bytes']
                if not isinstance(n,int) or n<=0 or written+n>recipe['target_bytes']:raise ValueError('Recipe size mismatch')
                if part['kind']=='copy':
                    offset=part['offset']
                    if not isinstance(offset,int) or offset<0 or offset+n>base.stat().st_size:raise ValueError('Copy outside base file')
                    source.seek(offset);data=source.read(n)
                else:
                    if archive.getinfo(part['entry']).file_size!=n:raise ValueError('Literal size differs')
                    data=archive.read(part['entry'])
                if len(data)!=n or hashlib.sha256(data).hexdigest()!=part['sha256']:raise ValueError('Recipe payload differs')
                destination.write(data);written+=n
        if written!=recipe['target_bytes'] or sha(target,check)!=expected['target_sha256']:raise ValueError('Restored A4 checkpoint differs')
        if archive.getinfo('head.bin').file_size!=recipe['head_bytes']:raise ValueError('Head size differs')
        head.write_bytes(archive.read('head.bin'))
        if sha(head,check)!=expected['head_sha256']:raise ValueError('Restored C checkpoint differs')
        check();target.replace(output/'best.pt');head.replace(output/'native_path_best.pt')
    return {'all_passed':True,'target_sha256':expected['target_sha256'],'head_sha256':expected['head_sha256'],
            'target_bytes':recipe['target_bytes'],'head_bytes':recipe['head_bytes'],'restoration':'byte-exact; no torch import, quantization or serialization'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    build=sub.add_parser('build');build.add_argument('--base',type=Path,required=True);build.add_argument('--target',type=Path,required=True);build.add_argument('--head',type=Path,required=True);build.add_argument('--out',type=Path,required=True)
    restore=sub.add_parser('restore');restore.add_argument('--base',type=Path,required=True);restore.add_argument('--package',type=Path,required=True);restore.add_argument('--package-sha256',required=True);restore.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();start=time.monotonic()
    def check():
        if time.monotonic()-start>120:raise TimeoutError('Two-minute checkpoint delivery budget')
    if args.action=='build':result=create_delta(args.base,args.target,args.head,args.out,FROZEN,check)
    else:result=restore_delta(args.base,args.package,args.out,FROZEN,args.package_sha256,check)
    result['wall_seconds']=time.monotonic()-start;print(json.dumps(result))


if __name__=='__main__':main()

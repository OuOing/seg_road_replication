"""Unpack the committed replay artifact and reject accidental local dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from reviewer_manifest import artifact_path, verify


LAUNCHER = r'''
import json, os, pathlib, runpy, site, sys
bundle=pathlib.Path(sys.argv[1]).resolve()
original=pathlib.Path(sys.argv[2]).resolve()
script=sys.argv[3]
allowed_sites=[pathlib.Path(p).resolve() for p in site.getsitepackages()]
sys.dont_write_bytecode=True
sys.path.insert(0,str(bundle/'code'))
def guard(event,args):
    if event=='import' and args[0].split('.')[0]=='torch':
        raise ImportError('REPLAY_GUARD: torch is blocked')
    if event in ('socket.connect','socket.getaddrinfo'):
        raise PermissionError('REPLAY_GUARD: networking is blocked')
    if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
        p=pathlib.Path(os.fsdecode(args[0])).resolve()
        if p.is_relative_to(original) and not p.is_relative_to(bundle) and not any(p.is_relative_to(s) for s in allowed_sites):
            raise PermissionError('REPLAY_GUARD: original repository access is blocked')
sys.addaudithook(guard)
probes=[]
try:open(original/'README.md','rb')
except PermissionError as e:
    assert str(e).startswith('REPLAY_GUARD:');probes.append('original_read_blocked')
else:raise RuntimeError('Local repository read was not blocked')
try:__import__('torch')
except ImportError as e:
    assert str(e).startswith('REPLAY_GUARD:');probes.append('torch_import_blocked')
else:raise RuntimeError('Torch import was not blocked')
try:sys.audit('socket.connect',None,('127.0.0.1',1))
except PermissionError as e:
    assert str(e).startswith('REPLAY_GUARD:');probes.append('network_audit_event_blocked')
else:raise RuntimeError('Network audit guard was not active')
sys.argv=[str(bundle/'code'/script)]
runpy.run_path(sys.argv[0],run_name='__main__')
print(json.dumps({'guard_probes':probes,'fresh_python_process':True,'isolated_python_flag':bool(sys.flags.isolated),
    'dependencies_reused':True,'fresh_installation':False,'os_security_sandbox':False,
    'torch_loaded':'torch' in sys.modules}))
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();begin=time.monotonic();original=Path(__file__).resolve().parents[1]
    archive=args.archive.resolve();archive_sha=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()
    work=original/'runs'/('reviewer_check_'+archive_sha[:12]);bundle=work/'unpacked'
    if work.exists() or args.out.exists():raise FileExistsError('Existing artifact validation; retain it before a new attempt')
    bundle.mkdir(parents=True);total=0;seen=set()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir():continue
            if info.filename in seen:raise ValueError('Duplicate archive entry')
            seen.add(info.filename);total+=info.file_size
            if total>30_000_000 or ((info.external_attr>>16)&0o170000)==0o120000:raise ValueError('Archive resource/link limit')
            destination=artifact_path(bundle,info.filename);destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(z.read(info))
    verification=verify(bundle)
    expected={r['path'] for r in json.loads((bundle/'manifest.json').read_text())['files']}|{'manifest.json'}
    assert seen==expected
    checks=[]
    def execute(command,limit):
        remaining=120-(time.monotonic()-begin)
        if remaining<=0:raise TimeoutError('Two-minute total replay validation budget')
        result=subprocess.run(command,cwd=bundle,capture_output=True,text=True,encoding='utf-8',timeout=min(limit,remaining))
        if result.returncode:
            (work/'failure.json').write_text(json.dumps({'command':command[-1],'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr},indent=2))
            raise RuntimeError('Isolated command failed; retained its failure record')
        return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    manifest_process=execute([sys.executable,'-I',str(bundle/'code/reviewer_manifest.py')],10)
    assert manifest_process[0]['all_passed'] and manifest_process[0]['files_checked']==verification['files_checked']
    for script,count_key,count in [('replay_public_ood.py','queries',99301),('replay_public_ood_bridges.py','candidates',15221)]:
        started=time.monotonic()
        output=execute([sys.executable,'-I','-c',LAUNCHER,str(bundle),str(original),script],35)
        assert len(output)==2
        result,isolation=output
        assert result['all_passed'] and result[count_key]==count and not isolation['torch_loaded']
        assert isolation['isolated_python_flag'] and len(isolation['guard_probes'])==3
        checks.append({'script':script,'result':result,'isolation':isolation,'process_wall_seconds':time.monotonic()-started})
    report={'all_passed':True,'source_commit':verification['source_commit'],'artifact_sha256':archive_sha,
        'artifact_bytes':archive.stat().st_size,'manifest_verification':verification,'commands':checks,
        'scope':'Git-byte export and guarded fresh-process replay of saved scores/effects using existing installed CPU dependencies; not a new OS/environment, GT or retraining validation',
        'archive_file_list_exact':True,'network_access_during_replay':False,'gpu_jobs_started':0,
        'unpacked_directory':str(bundle.relative_to(original)).replace('\\','/'),'wall_seconds':time.monotonic()-begin}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps({k:v for k,v in report.items() if k!='commands'}))


if __name__=='__main__':main()

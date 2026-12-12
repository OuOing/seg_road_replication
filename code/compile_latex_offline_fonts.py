"""Offline TeX check with CTAN font resources and an isolated input copy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--with-ams',action='store_true');parser.add_argument('--editorial-update',action='store_true');parser.add_argument('--compact-references',action='store_true');parser.add_argument('--cross-pipeline-update',action='store_true');args=parser.parse_args()
    suffix=('_ams' if args.with_ams else '')+('_editorial' if args.editorial_update else '')+('_compact' if args.compact_references else '')+('_cross_pipeline' if args.cross_pipeline_update else '')
    root=Path(__file__).resolve().parents[1];folder=root/'runs/tex_font_route';out=root/('experiments/results/2026-12-12/latex_offline_fonts'+suffix);out.mkdir(exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('Retain the original offline font check')
    archive=folder/'lm.zip';partial=folder/'lm.zip.part'
    if not archive.exists():partial.replace(archive)
    if archive.stat().st_size>25_000_000:raise ValueError('Font archive download cap exceeded')
    document=folder/'document';compiled=folder/('compiled'+suffix);document.mkdir(exist_ok=True);compiled.mkdir(exist_ok=True)
    extracted=[];total=0
    archives=[archive]
    if args.with_ams:
        ams=folder/'amsfonts.zip';part=folder/'amsfonts.zip.part'
        if not ams.exists():part.replace(ams)
        if ams.stat().st_size>10_000_000:raise ValueError('AMS package cap exceeded')
        archives.append(ams)
    for resource in archives:
      with zipfile.ZipFile(resource) as z:
        for entry in z.infolist():
            name=Path(entry.filename).name
            if entry.is_dir() or not (Path(name).suffix.lower() in ('.enc','.pfb','.tfm','.vf') or 'LICENSE' in name.upper() or name.upper()=='OFL.TXT'):continue
            total+=entry.file_size
            if total>100_000_000:raise ValueError('Selected font expansion cap exceeded')
            data=z.read(entry);target=document/name
            if target.exists() and target.read_bytes()!=data:raise ValueError('Different font resources have the same basename')
            target.write_bytes(data);extracted.append(name)
    original=root/'manuscripts/event_semantics_draft.tex';source=original.read_bytes()
    old=b'\\graphicspath{{../}{./}}';new=b'\\graphicspath{{../../../}{../../}{../}{./}}'
    if source.count(old)!=1:raise ValueError('Expected one exact graphic path declaration')
    derived=source.replace(old,new);input_file=document/'event_semantics_draft.tex';input_file.write_bytes(derived)
    env=os.environ.copy();env['TECTONIC_CACHE_DIR']=str(root/'runs/latex_bundle_cache')
    command=[shutil.which('tectonic'),'--only-cached','--untrusted','--keep-logs','--keep-intermediates','--outdir',str(compiled),str(input_file)]
    begin=time.monotonic();status=None
    with (folder/'offline_process.log').open('wb') as log:
        process=subprocess.Popen(command,cwd=document,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:status='hard_process_timeout';process.kill();process.wait(timeout=5)
        finally:
            if process.poll() is None:process.kill();process.wait(timeout=5)
    pdf=compiled/'event_semantics_draft.pdf'
    report={'status':status or ('completed' if process.returncode==0 and pdf.exists() else 'compile_failed'),'exit_code':process.returncode,
        'original_tex_sha256':hashlib.sha256(source).hexdigest(),'derived_tex_sha256':hashlib.sha256(derived).hexdigest(),
        'only_tex_edit':'Graphic search path extended to find the same two frozen figures from the isolated input directory',
        'font_source':'https://mirrors.tuna.tsinghua.edu.cn/CTAN/fonts/lm.zip','font_package':'Latin Modern 2.005; CTAN observed version',
        'font_archive_bytes':archive.stat().st_size,'font_archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'additional_archives':{p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in archives[1:]},
        'selected_font_files':len(extracted),'selected_font_bytes':total,'license_files':[n for n in extracted if 'LICENSE' in n.upper() or n.upper()=='OFL.TXT'],
        'network_disabled_by_only_cached':True,'budget_seconds':30,'wall_seconds':time.monotonic()-begin,
        'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest() if pdf.exists() else None,
        'pdf_path':str(pdf.relative_to(root)).replace('\\','/') if pdf.exists() else None,
        'log_tail':(folder/'offline_process.log').read_text(encoding='utf-8',errors='replace')[-1600:]}
    (out/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if report['status']!='completed':raise SystemExit(1)


if __name__=='__main__':main()

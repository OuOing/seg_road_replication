"""Compress lossless query tables and plot the completed OOF diagnostics."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root=Path('experiments/results/2026-12-08/samroad_native_confidence')
    summary=json.loads((root/'summary.json').read_text());files=[]
    for name in ('candidates.csv','oof.csv'):
        raw=(root/name).read_bytes();compressed=gzip.compress(raw,compresslevel=9,mtime=0)
        assert gzip.decompress(compressed)==raw
        (root/(name+'.gz')).write_bytes(compressed)
        files.append({'file':name+'.gz','raw_bytes':len(raw),'compressed_bytes':len(compressed),
                      'sha256':hashlib.sha256(compressed).hexdigest(),'decompressed_sha256':hashlib.sha256(raw).hexdigest()})
    with (root/'oof.csv').open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    y=np.array([int(r['label4']) for r in rows]);names=('raw_max','road_mean','platt','geometry')
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    axes[0].bar(names,[summary['strict_metrics'][n]['ap'] for n in names],color=['#6c899d','#a6bc98','#d09c64','#9b7fab'])
    axes[0].set_ylabel('AP (higher is better)');axes[0].set_ylim(0,.6)
    axes[1].bar(names,[summary['strict_metrics'][n]['brier'] for n in names],color=['#6c899d','#a6bc98','#d09c64','#9b7fab'])
    axes[1].set_ylabel('Brier (lower is better)');axes[1].set_ylim(0,.35)
    for name in ('raw_max','platt','geometry'):
        p=np.array([float(r[name]) for r in rows]);bins=np.minimum((p*10).astype(int),9)
        expected=[];observed=[]
        for b in range(10):
            keep=bins==b
            if keep.any():expected.append(p[keep].mean());observed.append(y[keep].mean())
        axes[2].plot(expected,observed,marker='o',label=name)
    axes[2].plot([0,1],[0,1],'--',color='gray');axes[2].set_xlim(0,1);axes[2].set_ylim(0,1)
    axes[2].set_xlabel('Reported score / mapped probability');axes[2].set_ylabel('Observed four-meter corridor proxy');axes[2].legend(fontsize=8)
    for axis in axes[:2]:axis.tick_params(axis='x',labelrotation=30)
    fig.suptitle(f'{summary["candidate_count"]} frozen queries / 14 fit sources; source-held OOF, proxy target only')
    fig.savefig(root/'oof_diagnostics.jpg',dpi=150,pil_kwargs={'quality':85});plt.close(fig)
    files.extend({'file':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n') if p.suffix=='.json' else p.read_bytes()).hexdigest()}
                 for p in (root/'summary.json',root/'oof_diagnostics.jpg'))
    (root/'artifacts.json').write_text(json.dumps({'files':files,'scope':'CSV gzip is lossless; raw local CSV is ignored to avoid duplicate large Git artifacts'},indent=2)+'\n')
    print(json.dumps({'compressed_files':files[:2]}))


if __name__=='__main__':main()

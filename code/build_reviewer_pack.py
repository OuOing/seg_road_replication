"""Export a bounded replay bundle from committed Git blobs, never local data."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
import time
import zipfile

from reviewer_manifest import artifact_path, verify


ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 30_000_000
FILES = (
    'code/replay_public_ood.py', 'code/replay_public_ood_bridges.py', 'code/audit_ood_holdout.py',
    'experiments/results/2026-12-11/ood_holdout/README.md',
    'experiments/results/2026-12-11/ood_holdout/candidates.csv.gz',
    'experiments/results/2026-12-11/ood_holdout/summary.json',
    'experiments/results/2026-12-11/ood_holdout/protocol.json',
    'experiments/results/2026-12-11/ood_holdout/images_acquired.json',
    'experiments/results/2026-12-11/ood_holdout/predictions_frozen.json',
    'experiments/results/2026-12-11/ood_holdout/graphs_acquired.json',
    'experiments/results/2026-12-11/ood_holdout/images_failure.json',
    'experiments/results/2026-12-12/ood_bridge_grouped/summary.json',
    'experiments/results/2026-12-12/ood_bridge_grouped/candidates.csv.gz',
    'experiments/results/2026-12-12/ood_bridge_grouped/attempt.json',
    'experiments/results/2026-12-12/ood_bridge_grouped/nonempty_dijkstra_validation.json',
    'experiments/results/2026-12-12/ood_bridge_inventory/summary.json',
    'experiments/results/2026-12-12/ood_bridge_effects/attempt.json',
    'experiments/results/2026-12-12/ood_bridge_effects/failure.json',
    'experiments/results/2026-12-08/matched_calibration/models_numeric.json',
    'experiments/results/2026-12-08/research_overview/overview.jpg',
    'experiments/results/2026-12-11/manuscript_figures/bridge_pair.jpg',
    'experiments/2026-12-11_ood_holdout_protocol.md',
    'experiments/2026-12-12_ood_confirmation_results.md',
    'experiments/2026-12-12_ood_replay_plan.md',
    'experiments/2026-12-12_ood_bridge_diagnostic_plan.md',
    'experiments/2026-12-12_ood_bridge_resource_plan.md',
    'experiments/2026-12-12_ood_bridge_grouped_plan.md',
    'experiments/2026-12-12_ood_bridge_verification_plan.md',
    'experiments/2026-12-12_ood_bridge_results.md',
    'manuscripts/event_semantics_article_source.json',
    'manuscripts/event_semantics_draft.tex', 'manuscripts/claim_evidence_matrix.md',
    'output/pdf/event_semantics_draft.pdf', 'output/pdf/visual_review.json',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', default='HEAD')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args();begin = time.monotonic()
    if not re.fullmatch(r'HEAD|[0-9a-fA-F]{7,40}', args.commit):
        raise ValueError('Use HEAD or a commit hash')
    def git(*arguments):
        remaining = 60 - (time.monotonic()-begin)
        if remaining <= 0:raise TimeoutError('Sixty-second artifact export budget')
        return subprocess.check_output(['git','-c','safe.directory=*',*arguments],cwd=ROOT,timeout=min(10,remaining))
    commit = git('rev-parse','--verify',args.commit+'^{commit}').decode().strip()
    output = (args.out or ROOT/'runs'/('reviewer_pack_'+commit[:8])).resolve()
    archive = output.parent/(output.name+'.zip')
    if output.exists() or archive.exists():raise FileExistsError('Do not replace an existing reviewer artifact')
    output.mkdir(parents=True);entries=[];total=0
    def save(relative,data,blob=None):
        nonlocal total
        total += len(data)
        if total > MAX_BYTES:raise ValueError('Artifact input cap exceeded')
        target=artifact_path(output,relative);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        entries.append({'path':relative,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
                        'git_blob_sha1':blob,'source':'pinned_git_blob' if blob else 'generated_replay_instruction_or_verifier'})
    for relative in FILES:
        raw=git('ls-tree','-z',commit,'--',relative)
        info,name=raw.rstrip(b'\0').split(b'\t',1);mode,kind,blob=info.decode().split()
        if mode!='100644' or kind!='blob' or name.decode()!=relative:raise ValueError('Expected the exact regular Git file')
        save(relative,git('cat-file','blob',blob),blob)
    dependencies={name:version(name) for name in ('numpy','scipy','scikit-learn','joblib','threadpoolctl')}
    save('requirements-replay.txt',(''.join(f'{name}=={value}\n' for name,value in dependencies.items())).encode())
    save('code/reviewer_manifest.py',Path(__file__).with_name('reviewer_manifest.py').read_bytes())
    readme=f'''# Public CPU replay artifact

Scientific assets and replay scripts are exact Git blobs from {commit}.
The manifest verifier and these instructions are generated delivery helpers.

1. Use Python 3.12. The actual check used 3.12.5 on Windows; other systems have not been tested.
2. Install CPU dependencies: `python -m pip install -r requirements-replay.txt`.
3. From this folder run `python code/reviewer_manifest.py`.
4. Run `python code/replay_public_ood.py`.
5. Run `python code/replay_public_ood_bridges.py`.

Expected populations: 99,301 OOD candidates with 39 graph conditions, and 15,221 bridge candidates with 9,955 observable effects. No imagery, GT files, models, CUDA, Git checkout or network access is required for steps 3-5 after dependency installation. Read the scope fields printed by both commands.

The first command replays saved proxy scores and graph construction. The second replays saved effects and score provenance, and checks a saved actual-graph validation record; it does not recompute GT distances. This is not independent annotation review, model retraining, new inference, a full official benchmark or a geographic-independence guarantee. The 13 tiles are viewed confirmation data. Human reviews remain zero at the source commit.

Read the PDF under output/pdf and editable TeX under manuscripts. The two referenced figures are included. The PDF was generated by ReportLab; compiling the TeX remains unverified. This is a research draft, not a submission-ready or anonymous artifact. The included historical subset README can link to files outside this bounded package; the five steps above are the supported entry points.

Source links remain in the manuscript. This package uses already public derived results and does not assign a new license or authorize redistribution of third-party raw data or weights. Large assets and full training reproduction require a separate delivery process.
'''
    save('REPLAY_README.md',readme.encode('utf-8'))
    manifest={'format':1,'source_commit':commit,'files':entries,'dependencies_observed':dependencies,
              'scope':'Bounded score/effect replay and paper snapshot; no raw imagery/GT/weights',
              'byte_convention':'Pinned Git blob bytes; generated helper bytes hashed literally'}
    (output/'manifest.json').write_bytes((json.dumps(manifest,indent=2)+'\n').encode())
    verification=verify(output)
    with zipfile.ZipFile(archive,'x') as z:
        for file in sorted(output.rglob('*')):
            if not file.is_file():continue
            info=zipfile.ZipInfo(file.relative_to(output).as_posix(),date_time=(1980,1,1,0,0,0))
            info.external_attr=0o100644<<16
            info.compress_type=zipfile.ZIP_STORED if file.suffix in ('.gz','.pdf','.jpg') else zipfile.ZIP_DEFLATED
            z.writestr(info,file.read_bytes())
    if archive.stat().st_size>MAX_BYTES:raise ValueError('Compressed artifact cap exceeded')
    record={'source_commit':commit,'artifact':str(archive),'artifact_sha256':hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),
            'artifact_bytes':archive.stat().st_size,'manifest_verification':verification,'export_wall_seconds':time.monotonic()-begin}
    archive.with_suffix('.build.json').write_bytes((json.dumps(record,indent=2)+'\n').encode())
    print(json.dumps(record))


if __name__=='__main__':main()

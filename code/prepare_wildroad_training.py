"""Prepare source-separated, physically scaled centerline-band fine-tuning data."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

import numpy as np
from PIL import Image, ImageDraw

from download_wildroad_train import REVISION, SHA256, SIZE
from prepare_wildroad_validation import plain_graph


def source_roles(sources):
    if len(sources) != len(set(sources)):
        raise ValueError('Source IDs must be unique')
    ordered = sorted(sources,key=lambda s:hashlib.sha256(('wildroad-role-20261207:'+s).encode()).hexdigest())
    first, second, third = int(.65*len(ordered)), int(.10*len(ordered)), int(.15*len(ordered))
    return {'backbone_fit':ordered[:first], 'backbone_select':ordered[first:first+second],
            'connection_fit':ordered[first+second:first+second+third],
            'connection_calibration':ordered[first+second+third:]}


def scaled_shape(height,width):
    return round(height*.3/(500/512)), round(width*.3/(500/512))


def raster_band(graph, original_hw, grid_hw):
    """Raster occupancy only: it intentionally cannot retain crossing turns."""
    height,width = original_hw
    grid_h,grid_w = grid_hw
    canvas = Image.new('L',(grid_w,grid_h))
    draw = ImageDraw.Draw(canvas)
    points = [(float(c)*grid_w/width,float(r)*grid_h/height) for r,c in graph['nodes']]
    for a,b in graph['edges']:
        draw.line([points[a],points[b]],fill=255,width=3)
    return canvas


def patch_origins(source, role, graph, original_hw, grid_hw, size=512):
    height,width = grid_hw
    if min(grid_hw) < size:
        raise ValueError('Source smaller than one physical-view window')
    seed = int.from_bytes(hashlib.sha256(('wildroad-patches-20261207:'+source).encode()).digest()[:8],'little')
    generator = np.random.default_rng(seed)
    def uniform():
        return int(generator.integers(height-size+1)),int(generator.integers(width-size+1))
    origins = [uniform() for _ in range(4 if role=='backbone_fit' else 8)]
    if role=='backbone_fit':
        valid = [(r,c) for r,c in graph['nodes'] if 0<=r<original_hw[0] and 0<=c<original_hw[1]]
        for _ in range(4):
            if not valid:
                origins.append(uniform())
                continue
            r,c = valid[int(generator.integers(len(valid)))]
            top = int(np.clip(round(r*height/original_hw[0])-size//2,0,height-size))
            left = int(np.clip(round(c*width/original_hw[1])-size//2,0,width-size))
            origins.append((top,left))
    return origins


def extract_archive(root,allow_incomplete=False):
    archive = root/'train.tar.gz'
    with archive.open('rb') as stream:
        if archive.stat().st_size != SIZE or hashlib.file_digest(stream,'sha256').hexdigest() != SHA256:
            raise ValueError('Pinned archive verification failed')
    raw = root/'raw'
    raw.mkdir(exist_ok=True)
    names = set()
    complete_members = []
    error = None
    try:
        with tarfile.open(archive,'r:gz') as bundle:
            for member in bundle:
                path = PurePosixPath(member.name)
                if path.is_absolute() or '..' in path.parts or '\\' in member.name or ':' in member.name:
                    raise ValueError('Unsafe archive path')
                if member.issym() or member.islnk():
                    raise ValueError('Archive links are unsupported')
                if not member.isfile() or path.suffix.lower() not in ('.jpg','.jpeg','.png','.pickle') or path.name.startswith('.'):
                    continue
                if path.name in names or member.size > 80*1024**2 or len(names)>=1000:
                    raise ValueError('Unexpected archive member count, size or duplicate')
                names.add(path.name)
                destination = raw/path.name
                # Read every complete member again, checking any retained copy
                # against the pinned decompression stream before reusing it.
                digest = hashlib.sha256()
                temporary = destination.with_suffix(destination.suffix+'.part')
                with bundle.extractfile(member) as source,temporary.open('wb') as target:
                    while block:=source.read(2**20):
                        digest.update(block)
                        target.write(block)
                if temporary.stat().st_size != member.size:
                    raise ValueError('Member shorter than its tar header')
                temporary.replace(destination)
                complete_members.append({'name':path.name,'bytes':member.size,'sha256':digest.hexdigest()})
    except EOFError as exc:
        if not allow_incomplete:
            raise
        error = str(exc)
    return raw,{'archive_stream_complete':error is None,'recovery_explicitly_enabled':allow_incomplete,
                'error':error,'complete_members':complete_members}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-incomplete-archive',action='store_true',help='Use only complete paired members before EOF; see amendment')
    args=parser.parse_args()
    root = Path('data/wildroad_train')
    output = Path('experiments/results/2026-12-07/wildroad_finetune')
    output.mkdir(parents=True,exist_ok=True)
    if (root/'prepared.json').exists():
        raise FileExistsError('Prepared data already exists; inspect before overwriting')
    raw,recovery = extract_archive(root,args.allow_incomplete_archive)
    allowed={m['name'] for m in recovery['complete_members']}
    images = {p.stem:p for p in raw.iterdir() if p.name in allowed and p.suffix.lower() in ('.jpg','.jpeg','.png')}
    graphs = {p.stem:p for p in raw.glob('*.pickle') if p.name in allowed}
    recovery.update({'unpaired_images':sorted(set(images)-set(graphs)),'unpaired_graphs':sorted(set(graphs)-set(images))})
    (output/'archive_recovery.json').write_text(json.dumps(recovery,indent=2),encoding='utf-8')
    if args.allow_incomplete_archive:
        retained=set(images)&set(graphs)
        images={s:p for s,p in images.items() if s in retained}
        graphs={s:p for s,p in graphs.items() if s in retained}
    if set(images) != set(graphs) or len(images)<50:
        raise ValueError('Need at least fifty matched training sources')
    existing = json.loads(Path('data/wildroad_validation/manifest.json').read_text())
    if set(images) & {s['source'] for s in existing['sources']}:
        raise ValueError('Official training/validation source IDs overlap')
    roles = source_roles(list(images))
    (output/'source_roles.json').write_text(json.dumps(roles,indent=2),encoding='utf-8')
    (root/'source_roles.json').write_text(json.dumps(roles,indent=2),encoding='utf-8')
    role_by_source = {s:r for r,sources in roles.items() for s in sources}
    converted = root/'graphs_json'
    converted.mkdir(exist_ok=True)
    for folder in ('images','masks','splits'):
        (root/folder).mkdir(exist_ok=True)
    records,patches = [],[]
    for source in sorted(images):
        graph = plain_graph(graphs[source].read_bytes())
        graph['coordinate_order']='row,column'
        (converted/(source+'.json')).write_text(json.dumps(graph),encoding='utf-8')
        role = role_by_source[source]
        with Image.open(images[source]) as image:
            image.load()
            width,height = image.size
            grid_hw = scaled_shape(height,width)
            record = {'source':source,'role':role,'width':width,'height':height,'grid_hw':grid_hw,
                      'nodes':len(graph['nodes']),'edges':len(graph['edges']),
                      'outside_nodes':sum(not (0<=r<height and 0<=c<width) for r,c in graph['nodes']),
                      'image_sha256':hashlib.sha256(images[source].read_bytes()).hexdigest(),
                      'graph_pickle_sha256':hashlib.sha256(graphs[source].read_bytes()).hexdigest()}
            if role in ('backbone_fit','backbone_select'):
                rgb = image.convert('RGB').resize(grid_hw[::-1],Image.Resampling.BILINEAR)
                mask = raster_band(graph,(height,width),grid_hw)
                for index,(top,left) in enumerate(patch_origins(source,role,graph,(height,width),grid_hw)):
                    stem = f'{source}_p{index:02d}'
                    box = (left,top,left+512,top+512)
                    crop,truth = rgb.crop(box),mask.crop(box)
                    crop.save(root/'images'/(stem+'.png'))
                    truth.save(root/'masks'/(stem+'.png'))
                    patches.append({'stem':stem,'source':source,'role':role,'top':top,'left':left,
                                    'positive_pixels':int(np.count_nonzero(np.asarray(truth)))})
        records.append(record)
        print(f'{len(records)}/{len(images)} sources; {len(patches)} patches',flush=True)
    for role in ('backbone_fit','backbone_select'):
        (root/'splits'/(role+'.txt')).write_text('\n'.join(p['stem'] for p in patches if p['role']==role)+'\n',encoding='utf-8')
    manifest = {'revision':REVISION,'archive_sha256':SHA256,'archive_bytes':SIZE,'source_count':len(images),
                'archive_stream_complete':recovery['archive_stream_complete'],'recovered_subset_only':not recovery['archive_stream_complete'],
                'recovery_mode':args.allow_incomplete_archive,
                'role_counts':{r:len(s) for r,s in roles.items()},'patch_counts':{r:sum(p['role']==r for p in patches) for r in roles},
                'target':'Three-pixel PIL centerline band, not road surface or native turn truth',
                'target_gsd':500/512,'sources':records,'patches':patches,'complete':True}
    (root/'prepared.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (output/'preparation.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('sources','patches')}),flush=True)


if __name__ == '__main__':
    main()

"""Compare new frozen imagery to old fingerprints without reading OOD GT."""
import hashlib
import json
from pathlib import Path
import time

from PIL import Image
from audit_source_overlap import phash


def main():
    started=time.monotonic()
    prior_file=Path('experiments/results/2026-12-11/source_overlap/summary.json')
    prior=json.loads(prior_file.read_text())['records']
    protocol_file=Path('experiments/results/2026-12-11/ood_holdout/protocol.json')
    protocol=json.loads(protocol_file.read_text())
    out=Path('experiments/results/2026-12-12/ood_image_overlap');out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Preserve first retrieval')
    records=[];retrieved=[]
    for number,entry in zip(protocol['sample_ids'],protocol['samples']):
        if time.monotonic()-started>60:raise TimeoutError('One-minute image retrieval budget')
        file=Path('data/global_scale_ood_holdout')/Path(entry['image']['path']).name
        digest=hashlib.sha256(file.read_bytes()).hexdigest();assert digest==entry['image']['sha256']
        with Image.open(file) as im:
            w,h=im.size;views=[im]+[im.crop(box) for box in ((0,0,w//2,h//2),(w//2,0,w,h//2),(0,h//2,w//2,h),(w//2,h//2,w,h))]
            hashes=[phash(view) for view in views]
        distances=[]
        for old in prior:
            distance=min((a^int(b,16)).bit_count() for a in hashes for b in old['phashes'])
            item={'tile_id':number,'old_source':old['source'],'old_role':old['role'],'minimum_hamming':distance}
            distances.append(item)
            if distance<=10:retrieved.append(item)
        records.append({'tile_id':number,'sha256':digest,'phashes':[f'{a:016x}' for a in hashes],
                        'closest_old_source':min(distances,key=lambda r:(r['minimum_hamming'],r['old_source']))})
    report={'scope':'Finite image duplicate retrieval only; not geographic independence or pretraining-exposure proof',
            'ood_images':13,'old_fingerprint_sources':len(prior),'source_pairs_compared':13*len(prior),
            'records':records,'retrieved':retrieved,'geometrically_verified_overlaps':None,
            'no_ood_labels_read':True,'no_samples_removed':True,'prior_sha256':hashlib.sha256(prior_file.read_bytes()).hexdigest(),
            'wall_seconds':time.monotonic()-started}
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'images':13,'source_pairs':13*len(prior),'retrieved':len(retrieved),'wall_seconds':report['wall_seconds']}))


if __name__=='__main__':main()

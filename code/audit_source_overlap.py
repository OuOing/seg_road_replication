"""Bounded duplicate retrieval and geometric overlap screening; no independence proof."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scipy.fft import dctn
from samroad_domain_data import dependency_paths


def phash(image):
    gray=np.asarray(image.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=float)
    block=dctn(gray,norm='ortho')[:8,:8].ravel();threshold=np.median(block[1:]);value=0
    for bit in block>threshold:value=(value<<1)|int(bit)
    return value


def main():
    start=time.monotonic();out=Path('experiments/results/2026-12-11/source_overlap');out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing overlap audit')
    roles_file=Path('data/wildroad_train/source_roles.json');roles=json.loads(roles_file.read_text());sources=sorted(s for group in roles.values() for s in group);assert len(sources)==len(set(sources))==95
    role_by={s:r for r,group in roles.items() for s in group};records=[]
    for source in sources:
        if time.monotonic()-start>180:raise TimeoutError('Three-minute overlap audit budget')
        file=Path(f'data/wildroad_train/raw/{source}.jpg')
        with Image.open(file) as image:
            w,h=image.size;gps=34853 in image.getexif();views=[image]+[image.crop(box) for box in ((0,0,w//2,h//2),(w//2,0,w,h//2),(0,h//2,w//2,h),(w//2,h//2,w,h))]
            hashes=[phash(v) for v in views]
        records.append({'source':source,'role':role_by[source],'size_wh':[w,h],'gps_exif_present':gps,'sha256':hashlib.file_digest(file.open('rb'),'sha256').hexdigest(),'phashes':[f'{x:016x}' for x in hashes]})
    pairs=[];duplicates=[]
    for i,a in enumerate(records):
        for b in records[i+1:]:
            distance=min((int(x,16)^int(y,16)).bit_count() for x in a['phashes'] for y in b['phashes'])
            if a['sha256']==b['sha256']:duplicates.append([a['source'],b['source']])
            if distance<=10:pairs.append({'first':a['source'],'last':b['source'],'min_phash_distance':distance,'cross_role':a['role']!=b['role']})
    pairs.sort(key=lambda r:(r['min_phash_distance'],r['first'],r['last']));chosen=pairs[:50]
    dependency_paths();import cv2
    cv2.setNumThreads(2);detector=cv2.ORB_create(nfeatures=1500,fastThreshold=10);cache={}
    def feature(source):
        if source not in cache:
            with Image.open(f'data/wildroad_train/raw/{source}.jpg') as image:
                image=image.convert('L');image.thumbnail((1024,1024),Image.Resampling.LANCZOS);gray=np.asarray(image)
            points,descriptors=detector.detectAndCompute(gray,None);cache[source]=(np.asarray([p.pt for p in points],dtype=np.float32),descriptors,gray.shape)
        return cache[source]
    verified=[]
    for index,pair in enumerate(chosen):
        if time.monotonic()-start>180:raise TimeoutError('Three-minute overlap audit budget')
        a,da,shapea=feature(pair['first']);b,db,shapeb=feature(pair['last']);item={**pair,'features':[len(a),len(b)],'ratio_matches':0,'inliers':0,'suspected_overlap':False}
        if da is not None and db is not None and len(db)>=2:
            matches=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2);good=[m for candidates in matches if len(candidates)==2 for m,n in [candidates] if m.distance<.75*n.distance];item['ratio_matches']=len(good)
            if len(good)>=4:
                pa=np.asarray([a[m.queryIdx] for m in good]);pb=np.asarray([b[m.trainIdx] for m in good]);cv2.setRNGSeed(20261211+index)
                matrix,mask=cv2.findHomography(pa,pb,cv2.RANSAC,3.,maxIters=2000,confidence=.995)
                if matrix is not None and mask is not None and np.isfinite(matrix).all():
                    keep=mask.ravel().astype(bool);n=int(keep.sum());coverage=[float(cv2.contourArea(cv2.convexHull(p[keep]))/np.prod(shape)) if n>=3 else 0. for p,shape in ((pa,shapea),(pb,shapeb))]
                    item.update(inliers=n,inlier_fraction=n/len(good),coverage=coverage,homography=matrix.tolist(),suspected_overlap=bool(n>=30 and n/len(good)>=.5 and min(coverage)>=.05))
        verified.append(item)
    report={'scope':'Bounded near-duplicate and overlap screening only; cannot establish geographic independence','source_count':95,'records':records,
        'exact_duplicates':duplicates,'all_pairs':4465,'retrieved_pairs':len(pairs),'verified_pairs':len(verified),'retrieved_unverified':len(pairs)-len(verified),'verification':verified,
        'suspected_overlaps':[r for r in verified if r['suspected_overlap']],'gps_exif_sources':sum(r['gps_exif_present'] for r in records),
        'roles_sha256':hashlib.sha256(roles_file.read_bytes()).hexdigest(),'wall_seconds':time.monotonic()-start,
        'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-11_source_overlap_audit_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ('source_count','exact_duplicates','retrieved_pairs','verified_pairs','retrieved_unverified','suspected_overlaps','gps_exif_sources','wall_seconds')}),flush=True)


if __name__=='__main__':main()

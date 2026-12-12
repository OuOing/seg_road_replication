import json,time,urllib.request,sys,hashlib
from pathlib import Path
sys.path.insert(0,'code')
from download_deadline import arm_download_deadline
out=Path('experiments/results/2026-12-12/ood_transport_probe');out.mkdir(parents=True,exist_ok=True)
if (out/'status.json').exists() or (out/'HEAD_failure.json').exists():raise FileExistsError('Do not repeat the transport probe')
p=json.loads(Path('experiments/results/2026-12-11/ood_holdout/protocol.json').read_text());entry=p['samples'][0]['image']
url=f'https://hf-mirror.com/datasets/gaetanbahl/Global-Scale-Road-Dataset/resolve/{p["revision"]}/{entry["path"]}'
t=arm_download_deadline(out,'HEAD',12,lambda:[]);start=time.monotonic()
try:
 with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(urllib.request.Request(url,method='HEAD',headers={'User-Agent':'Mozilla/5.0'}),timeout=8) as r:
  result={'status':'response','http_status':r.status,'content_length':r.headers.get('Content-Length'),'head_success':r.status==200}
except Exception as e:result={'status':'failed','error_type':type(e).__name__,'error':str(e),'head_success':False}
t.cancel();result.update(wall_seconds=time.monotonic()-start,requested_asset=entry['path'],new_images=0,new_labels=0,scope='One frozen image HEAD only; no body downloaded',probe_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(out/'status.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

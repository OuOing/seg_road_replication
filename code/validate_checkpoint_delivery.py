"""Build and restore the frozen model delivery, then verify CPU tensor identity."""
import hashlib
import json
from pathlib import Path
import time

import torch
from checkpoint_delta import FROZEN,create_delta,restore_delta,sha


def signature(state,check):
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        check();digest.update((name+'\0'+str(value.dtype)+'\0'+str(list(value.shape))+'\0').encode())
        digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main():
    start=time.monotonic();torch.set_num_threads(2)
    root=Path(__file__).resolve().parents[1];out=root/'experiments/results/2026-12-12/model_delivery';out.mkdir(exist_ok=True)
    if (out/'attempt.json').exists():raise FileExistsError('Retain the original model delivery attempt')
    run=root/'runs/model_delivery';run.mkdir(exist_ok=True)
    base=root/'runs/samroad_assets/cityscale_vitb_512_e10.ckpt';target=root/'runs/samroad_domain_decoder/best.pt';head=root/'runs/target_alignment/native_path_best.pt';package=run/'a4_c0_delta.zip'
    def check():
        if time.monotonic()-start>120:raise TimeoutError('Two-minute total model delivery budget')
    (out/'attempt.json').write_text(json.dumps({'identities':FROZEN,'budget_seconds':120,'package_cap_bytes':100_000_000,'no_gpu_or_network':True},indent=2))
    try:
        built=create_delta(base,target,head,package,FROZEN,check)
        restored=restore_delta(base,package,run/'restored',FROZEN,built['package_sha256'],check)
        original=torch.load(base,map_location='cpu',weights_only=True,mmap=True)['state_dict']
        trained=torch.load(target,map_location='cpu',weights_only=True,mmap=True)['state_dict']
        replay=torch.load(run/'restored/best.pt',map_location='cpu',weights_only=True,mmap=True)['state_dict']
        if original.keys()!=trained.keys() or trained.keys()!=replay.keys():raise ValueError('State keys differ')
        changed=[];elements=0
        for name,tensor in trained.items():
            check();other=replay[name]
            if tensor.dtype!=other.dtype or tensor.shape!=other.shape or not torch.equal(tensor,other):raise ValueError('Restored model tensor differs: '+name)
            if not bool(torch.isfinite(tensor).all()):raise ValueError('Nonfinite model state')
            if not torch.equal(original[name],tensor):changed.append(name)
            elements+=tensor.numel()
        prefixes=sorted({name.split('.')[0] for name in changed})
        if not set(prefixes).issubset({'map_decoder','topo_net'}):raise ValueError('Unexpected frozen-encoder change')
        c=torch.load(head,map_location='cpu',weights_only=True,mmap=True)['topo_state_dict']
        cr=torch.load(run/'restored/native_path_best.pt',map_location='cpu',weights_only=True,mmap=True)['topo_state_dict']
        assert c.keys()==cr.keys() and all(torch.equal(c[k],cr[k]) for k in c)
        trained_fingerprint=signature(trained,check);restored_fingerprint=signature(replay,check);assert trained_fingerprint==restored_fingerprint
        source=json.loads((root/'experiments/results/2026-12-08/samroad_assets/model_verified.json').read_text())
        record={'all_passed':True,'package':str(package.relative_to(root)).replace('\\','/'),**built,'restored':restored,
            'base_initialization':{k:source[k] for k in ('model_revision','url','bytes','sha256')},'frozen_identities':FROZEN,
            'model_state_tensors':len(trained),'model_state_elements':elements,'changed_tensors_from_initialization':len(changed),
            'changed_prefixes':prefixes,'restored_all_tensors_equal':True,'finite_model_state':True,
            'model_state_sha256':trained_fingerprint,'restored_model_state_sha256':restored_fingerprint,'head_state_tensors':len(c),'head_state_sha256':signature(c,check),
            'torch_version':torch.__version__,'gpu_jobs_started':0,'network_bytes_downloaded':0,
            'public_weight_package_uploaded':False,'distribution_rights_confirmed':False,
            'scope':'Local byte-exact checkpoint and CPU tensor reconstruction; not a new training/evaluation result or public model release',
            'wall_seconds':time.monotonic()-start}
        check();(out/'validation.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
    except Exception as error:
        (out/'failure.json').write_text(json.dumps({'type':type(error).__name__,'reason':str(error),'wall_seconds':time.monotonic()-start},indent=2));raise


if __name__=='__main__':main()

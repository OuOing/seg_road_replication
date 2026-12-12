"""Inventory exact sources and separate validated delivery from missing assets."""
import hashlib
import json
from pathlib import Path
import time


def main():
    begin=time.monotonic();root=Path(__file__).resolve().parents[1]
    out=root/'experiments/results/2026-12-12/asset_delivery';out.mkdir(exist_ok=True)
    if (out/'inventory.json').exists():raise FileExistsError('Existing asset delivery inventory')
    def read(relative):return json.loads((root/relative).read_text())
    vendor=read('experiments/results/2026-12-08/samroad_assets/source_manifest.json');checked=[]
    for record in vendor['entries']:
        content=(root/'runs/vendor/sam_road'/record['path']).read_bytes()
        assert hashlib.sha256(content).hexdigest()==record['sha256']
        assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()==record['git_blob']
        checked.append(record)
    prepared=read('experiments/results/2026-12-07/wildroad_finetune/preparation.json')
    roles={}
    for record in prepared['sources']:roles.setdefault(record['role'],[]).append(record['source'])
    assert len(prepared['sources'])==len({r['source'] for r in prepared['sources']})==95
    assert {key:len(value) for key,value in roles.items()}=={'backbone_fit':61,'backbone_select':9,'connection_fit':14,'connection_calibration':11}
    assert prepared['recovered_subset_only'] and not prepared['archive_stream_complete']
    trained=read('experiments/results/2026-12-08/samroad_domain_decoder/summary.json')
    assert set(trained['protocol']['roles']['backbone_fit'])==set(roles['backbone_fit'])
    assert set(trained['protocol']['roles']['backbone_select'])==set(roles['backbone_select'])
    delta=read('experiments/results/2026-12-12/model_delivery/validation.json');assert delta['all_passed']
    package=root/delta['package'];assert hashlib.file_digest(package.open('rb'),'sha256').hexdigest()==delta['package_sha256']
    protocol=read('experiments/results/2026-12-11/ood_holdout/protocol.json');assert len(protocol['samples'])==13
    report={'scope':'Source-role, code-byte and delivery inventory; reuses original raw-asset preparation hashes and recent exact checkpoint restoration record',
        'vendor_code':{'repository':'https://github.com/htcr/sam_road','source_commit':vendor['source_commit'],'sam_commit':vendor['sam_commit'],
            'verified_files':len(checked),'entries':checked,'samroad_license_observed':'MIT','sam_license_observed':'Apache-2.0',
            'license_scope':'Observed code licenses do not establish raw imagery, annotation, checkpoint or derived-weight redistribution rights'},
        'initial_checkpoint':delta['base_initialization'],'local_delta':{key:delta[key] for key in ('package','package_bytes','package_sha256','frozen_identities','restored_all_tensors_equal','model_state_tensors','changed_tensors_from_initialization','changed_prefixes')},
        'raw_training_data':{'revision':prepared['revision'],'archive_sha256':prepared['archive_sha256'],'archive_bytes':prepared['archive_bytes'],
            'publisher_url':f'https://huggingface.co/datasets/guanxiaofei/WildRoad/resolve/{prepared["revision"]}/train.tar.gz',
            'source_count':95,'archive_stream_complete':False,'recovered_subset_only':True,'roles':roles,
            'source_metadata':prepared['sources'],'fresh_raw_file_rehash_performed':False,'original_preparation_record':'experiments/results/2026-12-07/wildroad_finetune/preparation.json'},
        'ood_inputs':{'mirror_repository':'gaetanbahl/Global-Scale-Road-Dataset','revision':protocol['revision'],'sample_ids':protocol['sample_ids'],
            'samples':protocol['samples'],'source_count':13,'status':'Already viewed frozen confirmation subset, not a fresh test for a new method'},
        'execution_entry_points':{'public_scores':'code/replay_public_ood.py','public_effects':'code/replay_public_ood_bridges.py',
            'byte_exact_model_restoration':'code/checkpoint_delta.py restore','prepare_training':'code/prepare_wildroad_training.py',
            'domain_training':'code/finetune_samroad_domain.py','matched_head_training':'code/train_target_alignment_pilot.py',
            'matched_maps':'code/fit_matched_calibration_baselines.py','original_gt_effect_replay':'code/replay_lightweight_functional.py',
            'historical_ood_evaluation':'code/run_ood_holdout.py'},
        'limitations':['The local weight package is not a public model download; distribution rights remain unconfirmed',
            'Historical experiment scripts refuse to overwrite frozen output; do not delete evidence to rerun them',
            'No fresh machine, full training rerun or raw asset reacquisition was performed',
            'Image/GT geography and foundation pretraining exposure remain unverified','Actual human reviews remain zero'],
        'wall_seconds':time.monotonic()-begin}
    (out/'inventory.json').write_text(json.dumps(report,indent=2));print(json.dumps({'verified_vendor_files':len(checked),'role_counts':{k:len(v) for k,v in roles.items()},'delta_bytes':delta['package_bytes'],'ood_sources':13,'seconds':report['wall_seconds']}))


if __name__=='__main__':main()

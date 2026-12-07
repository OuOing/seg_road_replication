"""Fixed three-source paired evaluation, reusing verified initialization caches."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
from PIL import Image,ImageDraw
import torch

from model import SegRoad
from run_apls_controls import graph_json
from run_native_vector_transfer import model_grid_shape,native_graph,run_metric
from run_source_graph_metrics import skeleton_adjacency
from wildroad_transfer_pilot import SOURCES


def file_hash(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def infer_native(model,image,deadline,return_grid=False):
    width,height = image.size
    grid_h,grid_w = model_grid_shape(height,width)
    rgb = np.asarray(image.convert('RGB').resize((grid_w,grid_h),Image.Resampling.BILINEAR))
    padded = np.pad(rgb,((128,384),(128,384),(0,0)),mode='reflect')
    probability = np.empty((grid_h,grid_w),dtype=np.float32)
    with torch.inference_mode():
        for row in range(0,grid_h,256):
            for column in range(0,grid_w,256):
                if time.monotonic()>=deadline:
                    raise TimeoutError('Declared full-image inference budget reached')
                h,w = min(256,grid_h-row),min(256,grid_w-column)
                patch = padded[row:row+512,column:column+512].astype(np.float32)/255
                tensor = torch.from_numpy(patch.transpose(2,0,1).copy()).unsqueeze(0).to('cuda')
                logits,_ = model(tensor)
                probability[row:row+h,column:column+w]=torch.sigmoid(logits)[0,0,128:128+h,128:128+w].cpu().numpy()
    if return_grid:
        return probability
    return np.asarray(Image.fromarray(probability).resize((width,height),Image.Resampling.BILINEAR))


def main():
    started = time.monotonic()
    deadline = started+1800
    torch.set_num_threads(2)
    model_info = json.loads(Path('experiments/results/2026-12-07/wildroad_finetune/summary.json').read_text())
    output = Path('experiments/results/2026-12-07/adapted_native_graphs')
    output.mkdir(parents=True,exist_ok=True)
    if model_info['best_epoch']==0 or model_info['best_selection_iou_at_point5']-model_info['initialization_metrics']['iou']<.005:
        (output/'summary.json').write_text(json.dumps({'skipped':'Predeclared domain-learnability gate failed'}),encoding='utf-8')
        return
    if (output/'summary.json').exists():
        raise FileExistsError('Existing graph evaluation must not be overwritten')
    checkpoint = Path('runs/wildroad_finetune/best.pt')
    assert file_hash(checkpoint)==model_info['best_checkpoint_sha256']
    old = json.loads(Path('experiments/results/2026-12-07/native_vector_transfer/summary.json').read_text())
    model = SegRoad(model_size='s').to('cuda')
    model.load_state_dict(torch.load(checkpoint,map_location='cuda')['model'])
    model.eval()
    root = Path('data/wildroad_validation')
    run = Path('runs/adapted_native_graphs').resolve()
    run.mkdir(exist_ok=True)
    thresholds = sorted({.7,model_info['selected_threshold']}) if model_info['selected_threshold'] is not None else [.7]
    records = []
    for source in SOURCES:
        if time.monotonic()+30>=deadline:
            break
        reference = next(r for r in old['sources'] if r['source']==source)
        old_probability = Path('runs/native_vector_transfer')/source/'probability_native.npy'
        assert file_hash(old_probability)==reference['probability_sha256']
        graph_file = root/'graphs_json'/(source+'.json')
        assert file_hash(graph_file)==reference['original_graph_sha256']
        assert file_hash(root/'raw'/(source+'.jpg'))==reference['image_sha256']
        for kind in ('apls','topo'):
            value = reference['identity_'+kind]['value']
            assert value is not None and abs(value['mean' if kind=='apls' else 'f1']-1)<=.001
        # Revalidate the exact author implementations used for the old results.
        controls = json.loads(Path('experiments/results/2026-12-07/apls_controls/summary.json').read_text())
        assert file_hash(Path('runs/toolchains/apls.exe'))==controls['binary_sha256']
        topo = json.loads(Path('experiments/results/2026-12-07/topo_controls/summary.json').read_text())
        for name,sha in topo['source_sha256'].items():
            assert file_hash(Path('runs/vendor/MaGRoad/wildroad_metrics/metrics/topo')/name)==sha
        folder = run/source
        folder.mkdir(exist_ok=True)
        with Image.open(root/'raw'/(source+'.jpg')) as image:
            native = infer_native(model,image,deadline)
        np.save(folder/'probability_native.npy',native)
        raw = json.loads(graph_file.read_text())
        truth = native_graph(raw)
        conditions = []
        for threshold in thresholds:
            if time.monotonic()>=deadline:
                conditions.append({'threshold':threshold,'skipped':'Overall thirty-minute budget reached'})
                continue
            case = folder/('threshold_'+str(threshold).replace('.','p'))
            case.mkdir(exist_ok=True)
            (case/'debug').mkdir(exist_ok=True)
            mask = native>=threshold
            pixels = skeleton_adjacency(mask)
            predicted = {(r*.3,c*.3):[(y*.3,x*.3) for y,x in neighbors] for (r,c),neighbors in pixels.items()}
            for name,graph in (('gt',truth),('prediction',predicted)):
                (case/(name+'.p')).write_bytes(pickle.dumps(graph))
                (case/(name+'.json')).write_text(json.dumps(graph_json(graph)),encoding='utf-8')
            record = {'threshold':threshold,'positive_pixels':int(mask.sum()),'prediction_nodes':len(predicted),
                      'prediction_edges':sum(map(len,predicted.values()))//2}
            for kind in ('apls','topo'):
                if time.monotonic()+180>=deadline:
                    record[kind]={'skipped':'Insufficient overall budget for bounded metric'}
                else:
                    record[kind]=run_metric(case,case/'gt.p',case/'prediction.p',kind,'prediction')
            conditions.append(record)
        records.append({'source':source,'probability_sha256':file_hash(folder/'probability_native.npy'),
                        'initialization_threshold_point7':reference,'adapted_conditions':conditions})
        (output/'progress.json').write_text(json.dumps({'records':records},indent=2),encoding='utf-8')
        print(json.dumps({'source':source,'conditions':conditions}),flush=True)
    all_defined = len(records)==len(SOURCES) and all(
        condition.get(kind,{}).get('value') is not None
        for record in records for condition in record['adapted_conditions'] for kind in ('apls','topo'))
    summary = {'complete':all_defined,'evaluation_finished':True,'planned_sources':len(SOURCES),'processed_sources':len(records),
               'scope':'Three previously viewed development sources; no graph repair or risk calibration',
               'model_sha256':model_info['best_checkpoint_sha256'],'initial_model_sha256':old['checkpoint_sha256'],
               'source_records':records,'thresholds':thresholds,'wall_seconds':time.monotonic()-started,
               'plan_sha256_lf':hashlib.sha256(Path('experiments/2026-12-07_adapted_native_graph_plan.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if len(records)==len(SOURCES):
        plot_fixed_centers(root,run,thresholds,output)


def plot_fixed_centers(root,run,thresholds,output):
    os.environ.setdefault('MPLCONFIGDIR',str(Path('runs/matplotlib-cache').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(3,3,figsize=(12,12),layout='constrained')
    for row,source in enumerate(SOURCES):
        with Image.open(root/'raw'/(source+'.jpg')) as image:
            w,h=image.size
            left,top=(w-1024)//2,(h-1024)//2
            preview = image.crop((left,top,left+1024,top+1024)).resize((512,512)).convert('RGB')
        graph = json.loads((root/'graphs_json'/(source+'.json')).read_text())
        nodes = np.asarray(graph['nodes'])
        draw = ImageDraw.Draw(preview)
        for a,b in graph['edges']:
            points=nodes[[a,b]]
            draw.line([((float(c)-left)/2,(float(r)-top)/2) for r,c in points],fill=(40,255,40),width=1)
        axes[row,0].imshow(preview)
        for column,file in enumerate((Path('runs/native_vector_transfer')/source/'probability_native.npy',run/source/'probability_native.npy'),1):
            probability=np.load(file,mmap_mode='r',allow_pickle=False)
            axes[row,column].imshow(probability[top:top+1024,left:left+1024],vmin=0,vmax=1,cmap='magma')
        axes[row,0].set_title(source+' / RGB + native graph')
        axes[row,1].set_title('Initialization scores')
        axes[row,2].set_title('Adapted scores')
        for ax in axes[row]:
            ax.set_axis_off()
    fig.suptitle('Fixed native center windows for display; graph metrics use full images\nWildRoad / Guan et al. / CC BY 4.0 / development sources')
    fig.savefig(output/'paired_centers.jpg',dpi=110)
    plt.close(fig)


if __name__=='__main__':
    main()

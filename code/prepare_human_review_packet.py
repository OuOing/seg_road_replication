"""Prepare existing witness context and blank forms; never create human labels."""
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault('MPLCONFIGDIR', str(Path('runs/matplotlib-cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    result_root = ROOT / 'experiments/results/2026-12-11'
    witnesses_file = result_root / 'bridge_witnesses/summary.json'
    witnesses = json.loads(witnesses_file.read_text())['records']
    assert len(witnesses) == 7
    order = list(range(len(witnesses)))
    random.Random(20261211).shuffle(order)
    local = ROOT / 'runs/human_review_packet'
    output = result_root / 'human_review_packet'
    local.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'manifest.json').exists() or any(local.iterdir()):
        raise FileExistsError('Preserve previously prepared review packet')
    manifests = {}
    references = {}
    for cohort, path in [('development14', '2026-12-08/samroad_fit_cohort'),
                         ('roleout11', '2026-12-08/alignment_roleout')]:
        file = ROOT / 'experiments/results' / path / 'summary.json'
        manifests[cohort] = {record['source']: record for record in json.loads(file.read_text())['records']}
        prior = result_root / ('single_bridge' if cohort == 'development14' else 'single_bridge_roleout') / 'summary.json'
        references[cohort] = {record['source']: record for record in json.loads(prior.read_text())['records']}
    inputs = {str(witnesses_file.relative_to(ROOT)).replace('\\', '/'): sha(witnesses_file)}
    cases, keys = [], []
    for index, position in enumerate(order, 1):
        if time.monotonic() - started > 90:
            raise TimeoutError('Human-review preparation exceeded 90-second CPU budget')
        record = witnesses[position]
        source, cohort = record['source'], record['cohort']
        metadata = manifests[cohort][source]
        prediction = ROOT / (f'runs/samroad_fit_cohort/{source}/prediction.npz' if cohort == 'development14'
                             else f'runs/alignment_roleout/{source}/baseline.npz')
        expected = metadata['cache_sha256' if cohort == 'development14' else 'baseline_sha256']
        image_file = ROOT / f'data/wildroad_train/raw/{source}.jpg'
        gt_file = ROOT / f'data/wildroad_train/graphs_json/{source}.json'
        for file, digest in [(prediction, expected), (image_file, metadata['image_sha256']),
                             (gt_file, references[cohort][source]['gt_sha256'])]:
            name = str(file.relative_to(ROOT)).replace('\\', '/')
            if name not in inputs:
                inputs[name] = sha(file)
            if inputs[name] != digest:
                raise ValueError('Frozen witness input changed: ' + name)
        with np.load(prediction, allow_pickle=False) as bundle:
            points = bundle['points_rc'] * np.asarray(metadata['actual_gsd_yx'])
            edges = bundle['accepted_undirected_edges']
        raw = json.loads(gt_file.read_text())
        gt = np.asarray(raw['nodes'], dtype=float) * .3
        gt_edges = np.asarray(raw['edges'], dtype=int).reshape(-1, 2)
        a, b = map(int, record['candidate'])
        candidate = points[[a, b]]
        lo, hi = candidate.min(axis=0) - 100, candidate.max(axis=0) + 100
        with Image.open(image_file) as image:
            c0 = max(0, int(np.floor(lo[1] / .3)))
            r0 = max(0, int(np.floor(lo[0] / .3)))
            c1 = min(image.width, int(np.ceil(hi[1] / .3)) + 1)
            r1 = min(image.height, int(np.ceil(hi[0] / .3)) + 1)
            crop = np.asarray(image.crop((c0, r0, c1, r1)).convert('RGB'))
        # Original integer pixel coordinates are pixel centers, including in overlays.
        extent = (c0 * .3 - .15, c1 * .3 - .15, r1 * .3 - .15, r0 * .3 - .15)
        case = f'R{index:02d}'

        def background(axis):
            axis.imshow(crop, extent=extent)
            axis.set_xlim(extent[0], extent[1])
            axis.set_ylim(extent[2], extent[3])
            axis.set_aspect('equal')
            axis.set_xlabel('Column (m)')
            axis.set_ylabel('Row (m)')
            axis.plot(candidate[:, 1], candidate[:, 0], color='#ff3030', linewidth=2.2)
            for name, point in zip(['A', 'B'], candidate):
                axis.plot(point[1], point[0], 'o', color='white', markersize=4, markeredgecolor='black')
                axis.annotate(name, (point[1], point[0]), xytext=(5, 6), textcoords='offset points',
                              color='white', weight='bold', bbox={'facecolor': 'black', 'alpha': .6, 'pad': 1})

        def graph_layer(axis, nodes, links, color):
            segments = nodes[links]
            inside = ((segments[:, :, 1].max(axis=1) >= extent[0])
                      & (segments[:, :, 1].min(axis=1) <= extent[1])
                      & (segments[:, :, 0].max(axis=1) >= extent[3])
                      & (segments[:, :, 0].min(axis=1) <= extent[2]))
            axis.add_collection(LineCollection(segments[inside][:, :, ::-1], colors=color, linewidths=1.3))
            axis.plot(candidate[:, 1], candidate[:, 0], color='#ff3030', linewidth=2.2)

        first = local / f'{case}_image.jpg'
        fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
        background(ax)
        ax.set_title(f'{case}: image-only review; red = proposed path')
        fig.savefig(first, dpi=140)
        plt.close(fig)
        second = local / f'{case}_graphs.jpg'
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
        for axis in axes:
            background(axis)
        graph_layer(axes[0], gt, gt_edges, '#35e76b')
        graph_layer(axes[1], points, edges, '#43c6ff')
        axes[0].set_title(f'{case}: reference graph (green)')
        axes[1].set_title(f'{case}: original predicted graph (blue)')
        fig.savefig(second, dpi=140)
        plt.close(fig)
        cases.append({'case_id': case, 'image_only': str(first.relative_to(ROOT)).replace('\\', '/'),
                      'graph_context': str(second.relative_to(ROOT)).replace('\\', '/'),
                      'image_only_sha256': sha(first), 'graph_context_sha256': sha(second),
                      'crop_bounds_original_pixels_xyxy': [c0, r0, c1, r1],
                      'coordinate_convention': 'original pixel centers times 0.3 m; prediction actual GSD from frozen manifest'})
        keys.append({'case_id': case, 'source': source, 'cohort': cohort,
                     'candidate': [a, b], 'witness_record_index': position})
        print(json.dumps({'case_id': case, 'prepared': True}), flush=True)
    image_fields = ['case_id', 'reviewer_id', 'image_sufficient', 'candidate_geometry_support',
                    'candidate_topology_support', 'evidence_notes']
    graph_fields = ['case_id', 'reviewer_id', 'gt_topology_plausible', 'baseline_error_visible',
                    'endpoint_identity_issue', 'evidence_notes']
    for reviewer in ('A', 'B'):
        for phase, fields in [('image', image_fields), ('graph', graph_fields)]:
            with (output / f'reviewer_{reviewer}_{phase}.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows({'case_id': case['case_id']} for case in cases)
    (output / 'researcher_key.json').write_text(json.dumps(keys, indent=2) + '\n')
    report = {'scope': 'Seven purposively selected existing witnesses; preparation only, not human validation',
              'case_count': 7, 'distinct_source_files': len({record['source'] for record in keys}),
              'human_reviews_completed': 0, 'all_annotation_fields_blank': True,
              'selection_seed': 20261211, 'cases': cases, 'input_sha256': inputs,
              'third_party_imagery_uploaded_to_git': False,
              'blinding_scope': 'Hide model names, scores, distances and assigned witness kind; GT is visible only in graph phase. Researcher key remains separate.',
              'population_error_rate_supported': False, 'wall_seconds': time.monotonic() - started}
    (output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'prepared_cases': 7, 'local_images': 14, 'human_reviews_completed': 0,
                      'wall_seconds': report['wall_seconds']}), flush=True)


if __name__ == '__main__':
    main()

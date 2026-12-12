"""Replay manuscript tables from versioned scores; never refit or read new GT."""
import csv
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'experiments/results'


def main():
    started = time.monotonic()
    inputs = {}
    comparisons = []

    def read(relative):
        if time.monotonic() - started > 120:
            raise TimeoutError('Manuscript replay exceeded 120-second CPU budget')
        path = ROOT / relative
        inputs[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.name.endswith('.csv.gz'):
            with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
                return list(csv.DictReader(stream))
        return json.loads(path.read_text(encoding='utf-8'))

    def measures(rows, label, score):
        y = np.asarray([int(row[label]) for row in rows])
        p = np.asarray([float(row[score]) for row in rows])
        if not len(y) or not np.isin(y, [0, 1]).all():
            raise ValueError('Nonempty binary labels required')
        if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
            raise ValueError('Scores must be finite probabilities')
        if len(np.unique(y)) != 2:
            raise ValueError('AP is undefined for the planned replay population')
        return {'n': len(y), 'positive': int(y.sum()),
                'ap': float(average_precision_score(y, p)),
                'brier': float(np.mean((p - y) ** 2))}

    def compare(actual, expected, name):
        for key in ('n', 'positive'):
            if key in actual and actual[key] != expected[key]:
                raise ValueError(f'{name}: {key} denominator differs')
        error = {key: abs(actual[key] - expected[key]) for key in ('ap', 'brier')}
        if max(error.values()) > 1e-10:
            raise ValueError(f'{name}: metric mismatch {error}')
        comparisons.append({'condition': name, 'replayed': actual, 'absolute_error': error})

    article = read('manuscripts/event_semantics_article_source.json')
    tables = [value['rows'] for kind, value in article['blocks'] if kind == 'table']
    if len(tables) != 6:
        raise ValueError('Expected the six frozen manuscript tables')
    path_models = ['baseline', 'matched_platt', 'matched_geometry', 'native_path']
    path_results = []
    path_sources = []
    for group, directory, expected_sources in (
            ('development', 'alignment_comparison', 14),
            ('roleout', 'alignment_roleout_comparison', 11)):
        prefix = f'experiments/results/2026-12-08/{directory}'
        rows = read(prefix + '/predictions.csv.gz')
        summary = read(prefix + '/summary.json')
        raw_sha = hashlib.sha256(gzip.decompress(
            (ROOT / prefix / 'predictions.csv.gz').read_bytes())).hexdigest()
        if raw_sha != summary['raw_predictions_sha256']:
            raise ValueError('Original prediction-table hash changed')
        sources = {row['source'] for row in rows}
        if len(sources) != expected_sources:
            raise ValueError('Source count differs from manuscript')
        path_sources.append(sources)
        result = {}
        for score in path_models:
            for radius, label in [('strict', 'label4'), ('relaxed', 'label8')]:
                actual = measures(rows, label, score)
                compare(actual, summary['models'][score][radius], f'{group}/{score}/{radius}')
                if radius == 'strict':
                    result[score] = actual
        path_results.append(result)
    if path_sources[0] & path_sources[1]:
        raise ValueError('Development and role-out source IDs overlap')
    for index, score in enumerate(path_models, 1):
        expected = [f'{result[score][metric]:.4f}' for result in path_results
                    for metric in ('ap', 'brier')]
        if tables[0][index][1:] != expected:
            raise ValueError(f'Table 1 display mismatch: {score}')

    functional_results = []
    conjunction = []
    for group, directory, bridge_directory, expected_sources in (
            ('development', 'functional_oof', 'single_bridge', 14),
            ('roleout', 'functional_roleout', 'single_bridge_roleout', 11)):
        prefix = f'experiments/results/2026-12-11/{directory}'
        predictions = read(prefix + '/predictions_features.csv.gz')
        summary = read(prefix + '/summary.json')
        bridge_prefix = f'experiments/results/2026-12-11/{bridge_directory}'
        candidates = read(bridge_prefix + '/candidates.csv.gz')
        bridge_summary = read(bridge_prefix + '/summary.json')
        key = lambda row: (row['source'], int(row['first']), int(row['last']))
        lookup = {key(row): row for row in candidates}
        if len(lookup) != len(candidates) or len(predictions) != len(candidates):
            raise ValueError('Candidate/prediction identities do not agree')
        if len({row['source'] for row in candidates}) != expected_sources:
            raise ValueError('Functional source count changed')
        seen = set()
        for prediction in predictions:
            identity = key(prediction)
            if identity in seen:
                raise ValueError('Duplicate functional prediction')
            seen.add(identity)
            row = lookup[identity]
            if row['observable'] != prediction['observable']:
                raise ValueError('Observed/unknown role changed')
            if row['observable'] == 'True':
                if int(row['beneficial_strict']) != int(prediction['label']):
                    raise ValueError('Functional labels changed')
            elif row['beneficial_strict'] or prediction['label']:
                raise ValueError('An unobservable candidate was assigned a binary label')
        observed = [row for row in predictions if row['observable'] == 'True']
        result = {}
        for score in ('baseline', 'matched_geometry', 'native_path', 'F1_path', 'F2_local', 'F3_graph'):
            actual = measures(observed, 'label', score)
            compare(actual, summary['results'][score]['pooled'], f'{group}/functional/{score}')
            result[score] = actual
        functional_results.append(result)
        count = {'group': group, 'all': len(candidates), 'observed': len(observed),
                 'unknown': len(candidates) - len(observed),
                 'functional_positive': sum(int(row['beneficial_strict'])
                                            for row in candidates if row['observable'] == 'True'),
                 'path_positive': sum(int(row['label4']) for row in candidates)}
        joint_by_source = {}
        for source in sorted({row['source'] for row in candidates}):
            joint_by_source[source] = sum(row['observable'] == 'True'
                and row['beneficial_strict'] == '1' and row['label4'] == '1'
                for row in candidates if row['source'] == source)
        count['joint_positive'] = sum(joint_by_source.values())
        count['joint_by_source'] = joint_by_source
        count['joint_positive_sources'] = sum(value > 0 for value in joint_by_source.values())
        for field, original in [('all', 'candidate_count'), ('observed', 'observable'),
                                ('unknown', 'unobservable'), ('functional_positive', 'beneficial_strict')]:
            if count[field] != bridge_summary[original]:
                raise ValueError(f'Bridge summary mismatch: {group}/{field}')
        conjunction.append(count)
    display_models = ['matched_geometry', 'native_path', 'F1_path', 'F2_local', 'F3_graph']
    for index, score in enumerate(display_models, 1):
        expected = [f'{result[score][metric]:.4f}' for result in functional_results
                    for metric in ('ap', 'brier')]
        if tables[1][index][1:] != expected:
            raise ValueError(f'Table 2 display mismatch: {score}')
    if [record['joint_positive'] for record in conjunction] != [49, 8]:
        raise ValueError('The stated 49/8 conjunction does not replay')

    prefix = 'experiments/results/2026-12-11/external_frozen_pilot'
    rows = read(prefix + '/candidates.csv.gz')
    summary = read(prefix + '/summary.json')
    for index, record in enumerate(summary['records'], 1):
        subset = [row for row in rows if row['source'] == record['source']]
        strict = {}
        for score in ('score_max', 'matched_platt', 'matched_geometry', 'native_path'):
            for radius, label in [('strict', 'label4'), ('relaxed', 'label8')]:
                actual = measures(subset, label, score)
                compare(actual, record['metrics'][score][radius],
                        f'external/{record["source"]}/{score}/{radius}')
                if radius == 'strict':
                    strict[score] = actual
        expected = [f'{strict[score][metric]:.4f}' for score, metric in
                    [('score_max', 'ap'), ('matched_geometry', 'ap'),
                     ('native_path', 'ap'), ('native_path', 'brier')]]
        if tables[2][index] != [f'{record["source"]} ({len(subset)})', *expected]:
            raise ValueError('Table 3 display mismatch')
    if len(rows) != 1256 or sum(int(row['label4']) for row in rows) != 425:
        raise ValueError('External pooled population does not replay')
    for index, (directory, label) in enumerate([
            ('single_bridge', 'beneficial_strict'), ('single_bridge_roleout', 'beneficial_strict'),
            ('joint_native_pilot', 'functional')], 1):
        rows = read(f'experiments/results/2026-12-11/{directory}/candidates.csv.gz')
        observed = [row for row in rows if row['observable'] == 'True']
        finite = [row for row in observed if row[label] == '1']
        gain = [row for row in finite if float(row['positive_pair_error_reduction_sum']) > 1e-12]
        values = [len(observed), len(finite), len(gain),
                  sum(row['label4'] == '1' for row in finite), sum(row['label4'] == '1' for row in gain)]
        if tables[3][index][1:] != [str(value) for value in values]:
            raise ValueError(f'Table 4 event counts do not replay: {directory}')
    shared = read('experiments/results/2026-12-12/common_control_context/summary.json')
    assert shared['all_fourteen_completed'] and shared['previous_populations_selections_and_outcomes_replayed']
    for index, model in enumerate(('SegRoad','SAM_Road'),1):
        items = [r['outcomes'][model] for r in shared['records']]
        expected = [f'{sum(r[key] for r in items)/14:.6f}' for key in
                    ('baseline_mean_clipped_error','after_mean_clipped_error','mean_distance_error_improvement')]
        expected += [str(sum(r['new_false_reachable_pairs'] for r in items)),str(sum(r['maximum_loss']>1e-8 for r in items))+'/14']
        assert tables[4][index][1:] == expected
        assert all(r['independent_component_counter_passed'] for r in items)
    ood = read('experiments/results/2026-12-11/ood_holdout/summary.json')
    rows = read('experiments/results/2026-12-11/ood_holdout/candidates.csv.gz')
    assert len(rows) == 99301 and sum(int(r['label4']) for r in rows) == 14933
    assert len(ood['records']) == 13
    source_measures = {name: [] for name in ('score_max','matched_platt','matched_geometry','native_path')}
    for record in ood['records']:
        selected = [r for r in rows if r['source'] == record['source']]
        for name in source_measures:
            for radius,label in [('strict','label4'),('relaxed','label8')]:
                actual = measures(selected,label,name)
                compare(actual, record['metrics'][name][radius], f'ood/{record["source"]}/{name}/{radius}')
                if radius == 'strict':source_measures[name].append(actual)
    for index,name in enumerate(source_measures,1):
        pooled = measures(rows,'label4',name)
        macro = {key:float(np.mean([r[key] for r in source_measures[name]])) for key in ('ap','brier')}
        compare(pooled,ood['models'][name]['pooled'],f'ood/{name}/pooled')
        compare(macro,ood['models'][name]['macro'],f'ood/{name}/macro')
        expected = [f'{m[key]:.4f}' for m in (pooled,macro) for key in ('ap','brier')]
        assert tables[5][index][1:] == expected
    bridge_summary = read('experiments/results/2026-12-12/ood_bridge_grouped/summary.json')
    bridge_rows = read('experiments/results/2026-12-12/ood_bridge_grouped/candidates.csv.gz')
    observed = [r for r in bridge_rows if r['observable']=='True']
    assert len(bridge_rows)==15221 and len(observed)==9955
    bridge_aps = {}
    for name in ('score_max','matched_geometry','native_path'):
        value = measures(observed,'functional',name)['ap']
        assert abs(value-bridge_summary['functional_ranking_ap'][name])<1e-12
        bridge_aps[name]=value
    assert sum(r['joint4_gain']=='1' for r in bridge_rows)==15
    assert sum(r['label4']=='1' for r in observed)==107
    bridge_validation=read('experiments/results/2026-12-12/ood_bridge_grouped/nonempty_dijkstra_validation.json')
    assert bridge_validation['all_passed'] and bridge_validation['additional_nonempty_checks']==65
    cross = read('experiments/results/2026-12-12/cross_pipeline_ood_typed/summary.json')
    cross_check = read('experiments/results/2026-12-12/cross_pipeline_ood_typed/verification.json')
    assert cross['all_thirteen_completed'] and cross_check['all_passed']
    assert cross_check['functional_values_checked']==234 and cross_check['maximum_absolute_metric_error']==0
    assert cross_check['selected_sam_path_labels_compared_to_frozen_public_csv']==520
    assert sum(r['common_controls'] for r in cross['records'])==2807
    assert sum(r['clipped_original_nodes'] for r in cross['records'])==26943
    assert sum(r['accepted_each'] for r in cross['records'])==260
    cross_text=' '.join(v for kind,v in article['blocks'] if kind=='paragraph' and
                        ('2,807 common' in v or 'Only about 10.4%' in v))
    for name,recovered,incorrect,shortened,damaged in [('SegRoad',1574,22,6,7),('SAM_Road',20236,227,9,10)]:
        outcomes=[r['outcomes'][name] for r in cross['records']]
        assert sum(r['recovered_positive_pairs'] for r in outcomes)==recovered
        assert sum(r['new_false_reachable_pairs'] for r in outcomes)==incorrect
        assert sum(r['maximum_shortening_loss']>1e-8 for r in outcomes)==shortened
        assert sum(r['maximum_loss']>1e-8 for r in outcomes)==damaged
        assert all(r['independent_component_counter_passed'] for r in outcomes)
        for key in ('baseline_mean_clipped_error','after_mean_clipped_error'):
            assert f'{np.mean([r[key] for r in outcomes]):.6f}' in cross_text
    assert '10.4%' in cross_text and '1,574 and 20,236' in cross_text and '22 and 227' in cross_text
    report = {'scope': 'Frozen-score replay including completed OOD scores and common-control table transcription; no fitting, images, weights or GT access',
              'all_passed': True, 'metric_pairs_replayed': len(comparisons),
              'numeric_table_cells_verified': 89, 'common_control_table_checks': True, 'ood_table_checks': True, 'maximum_absolute_metric_error':
                  max(max(item['absolute_error'].values()) for item in comparisons),
              'bridge_populations': conjunction, 'ood_bridge_supplementary_ap_replayed': bridge_aps,
              'ood_bridge_nonempty_dijkstra_record_checked': True, 'comparisons': comparisons,
              'posthoc_cross_pipeline_ood_paragraph_verified': True,
              'posthoc_cross_pipeline_ood_cached_values_checked':234,
              'inputs_sha256': inputs, 'wall_seconds': time.monotonic() - started}
    out = RESULTS / '2026-12-11/manuscript_evidence'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('all_passed', 'metric_pairs_replayed',
          'numeric_table_cells_verified', 'maximum_absolute_metric_error', 'wall_seconds')}))


if __name__ == '__main__':
    main()

"""Compare archived B MLP end-position scores with existing A/C end scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import kendalltau, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fingerprint(path):
    return {'path': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def resolve_source(spec):
    return {key: (ROOT / value).resolve() for key, value in spec.items()}


def load_end_scores(method, condition, spec):
    files = resolve_source(spec)
    scores_doc, task = read_json(files['scores']), read_json(files['task'])
    if scores_doc.get('unit') != 'mlp_layer_token':
        raise ValueError(f'{method}/{condition}: expected mlp_layer_token')
    if scores_doc.get('model_name') != task.get('model_name') or scores_doc.get('metric') != task.get('metric'):
        raise ValueError(f'{method}/{condition}: score/task model or metric mismatch')
    prompts = task.get('prompts', [])
    ids = [p.get('id') for p in prompts]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'{method}/{condition}: empty task or duplicate prompt IDs')
    end_positions = {p.get('answer_position') for p in prompts}
    if len(end_positions) != 1:
        raise ValueError(f'{method}/{condition}: answer positions vary by prompt')
    end_position = next(iter(end_positions))
    layers = task['component_scope']['layers']
    raw = {}
    for row in scores_doc.get('component_scores', []):
        key = (int(row['layer']), int(row['token_position']))
        value = float(row['score'])
        if not math.isfinite(value) or value < 0 or key in raw:
            raise ValueError(f'{method}/{condition}: invalid or duplicate score {key}')
        raw[key] = value
    scope = task['component_scope']
    expected = {(layer, pos) for layer in scope['layers'] for pos in scope['token_positions']}
    if set(raw) != expected:
        raise ValueError(f'{method}/{condition}: score coordinates do not match task scope')

    if method == 'B':
        if scores_doc.get('method') != 'activation_patching':
            raise ValueError(f'{method}/{condition}: unexpected method')
        alignment = scores_doc.get('method_params', {}).get('position_alignment')
        if alignment != 'answer_relative' or len(scope['token_positions']) != 1:
            raise ValueError(f'{method}/{condition}: B must have one answer-relative position')
        position = scope['token_positions'][0]
        semantic_position = 'answer_relative_end'
    else:
        if scores_doc.get('method') != ('attribution_graph' if method == 'A' else 'integrated_gradients'):
            raise ValueError(f'{method}/{condition}: unexpected method')
        position = end_position
        semantic_position = f'absolute_end_position_{position}'
        if position not in scope['token_positions']:
            raise ValueError(f'{method}/{condition}: answer position absent from score grid')

    projected = {(layer, 'end'): raw[(layer, position)] for layer in layers}
    return {
        'scores': projected,
        'n_prompts': len(prompts),
        'model': scores_doc['model_name'],
        'metric': scores_doc['metric'],
        'position': position,
        'semantic_position': semantic_position,
        'layers': layers,
        'provenance': {k: fingerprint(v) for k, v in files.items()},
        'method_params': scores_doc.get('method_params', {}),
    }


def compare(a, b, ks):
    if set(a) != set(b) or not a:
        raise ValueError('End-position comparison requires the same nonempty layer set')
    layers = sorted(a)
    x, y = [a[k] for k in layers], [b[k] for k in layers]
    variable = len(set(x)) > 1 and len(set(y)) > 1
    ra = {k: rankdata(-np.asarray(x), method='average')[i] for i, k in enumerate(layers)}
    rb = {k: rankdata(-np.asarray(y), method='average')[i] for i, k in enumerate(layers)}
    oa = sorted(layers, key=lambda k: (-a[k], k))
    ob = sorted(layers, key=lambda k: (-b[k], k))
    top = {}
    for k in ks:
        n = min(k, len(layers))
        sa, sb = set(oa[:n]), set(ob[:n])
        common = sorted(sa & sb)
        top[str(k)] = {
            'effective_k': n, 'common_count': len(common),
            'jaccard': len(common) / len(sa | sb),
            'disagreement': 1 - len(common) / len(sa | sb),
            'common_layers': common,
            'selected_first': sorted(sa), 'selected_second': sorted(sb),
            'only_first': [x for x in oa[:n] if x not in sb],
            'only_second': [x for x in ob[:n] if x not in sa],
        }
    return {
        'n_layers': len(layers),
        'spearman': float(spearmanr(x, y).statistic) if variable else None,
        'kendall_tau_b': float(kendalltau(x, y, variant='b').statistic) if variable else None,
        'top_k': top,
        'rank_disagreement': [
            {'layer': layer, 'rank_first': float(ra[layer]), 'rank_second': float(rb[layer]),
             'absolute_rank_difference': float(abs(ra[layer] - rb[layer])),
             'score_first': a[layer], 'score_second': b[layer]}
            for layer in sorted(layers, key=lambda l: (-abs(ra[l] - rb[l]), l))
        ],
    }


def reserve_dir(root):
    root.mkdir(parents=True, exist_ok=True)
    stem = datetime.now(timezone.utc).strftime('%Y%m%dT%H%MZ')
    n = 1
    while True:
        candidate = root / (stem if n == 1 else f'{stem}_{n:02d}')
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            n += 1


def run(config_path):
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    conditions, ks = cfg['conditions'], cfg['top_k']
    results = {'projection': '(layer, end)', 'conditions': {}, 'batch_cross_condition': {}}
    source_manifest = {}
    for batch, b_specs in cfg['method_b'].items():
        batch_rows = {}
        for condition in conditions:
            data = {
                'A': load_end_scores('A', condition, cfg['method_a'][condition]),
                'B': load_end_scores('B', condition, b_specs[condition]),
                'C': load_end_scores('C', condition, cfg['method_c'][condition]),
            }
            layer_sets = {tuple(row['layers']) for row in data.values()}
            if len(layer_sets) != 1:
                raise ValueError(f'{batch}/{condition}: methods have different layers')
            models = {row['model'] for row in data.values()}
            metrics = {row['metric'] for row in data.values()}
            if len(models) != 1 or len(metrics) != 1:
                raise ValueError(f'{batch}/{condition}: methods have different model or metric')
            pairs = {}
            for first, second in itertools.combinations(('A', 'B', 'C'), 2):
                pairs[f'{first}_vs_{second}'] = compare(data[first]['scores'], data[second]['scores'], ks)
            results['conditions'].setdefault(condition, {})[batch] = pairs
            batch_rows[condition] = data
            source_manifest[f'{batch}/{condition}'] = {
                method: {k: v for k, v in row.items() if k != 'scores'}
                for method, row in data.items()
            }
        results['batch_cross_condition'][batch] = compare(
            batch_rows['en']['B']['scores'], batch_rows['zh']['B']['scores'], ks)

    targeted_path = (ROOT / cfg['targeted_zh_enname_summary']).resolve()
    targeted = read_json(targeted_path)
    selected_ids = targeted.get('selected_ids', [])
    if len(selected_ids) != 79 or len(set(selected_ids)) != 79:
        raise ValueError('Targeted mixed-name summary must contain 79 unique paired IDs')
    targeted_rows = []
    for layer in ('mlp23', 'mlp24', 'mlp25'):
        for intervention in ('zero_on_clean', 'corrupted_on_clean', 'clean_on_corrupted'):
            for condition in ('en', 'zh', 'zh_enname', 'mixed_minus_zh', 'mixed_minus_en'):
                entry = targeted['score'][layer][intervention][condition]
                if entry['n'] != 79 or len(entry['ci95']) != 2:
                    raise ValueError('Invalid targeted mixed-name score coverage')
                targeted_rows.append(dict(layer=layer, intervention=intervention, condition=condition,
                                          n=entry['n'], mean=entry['mean'], ci95_low=entry['ci95'][0],
                                          ci95_high=entry['ci95'][1]))
    results['targeted_zh_enname'] = {
        'n_pairs': len(selected_ids), 'definition': targeted['definition'],
        'score': targeted['score'], 'generation': targeted['generation'],
        'interpretation': 'signed targeted intervention effects; layers 23-25 at end only; not ComponentScores importance rankings',
    }
    source_manifest['targeted_zh_enname'] = fingerprint(targeted_path)

    out = reserve_dir((ROOT / cfg['output_root']).resolve())
    (out / 'metrics.json').write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    manifest = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'config': fingerprint(config_path.resolve()),
        'script': fingerprint(Path(__file__).resolve()),
        'sources': source_manifest,
        'interpretation': 'descriptive end-position ranking; samples differ across methods and batches are not pooled',
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'config_used.yaml').write_text(config_path.read_text(encoding='utf-8'), encoding='utf-8')
    rows = []
    for condition, batches in results['conditions'].items():
        for batch, pairs in batches.items():
            for pair, metric in pairs.items():
                for k, top in metric['top_k'].items():
                    rows.append({'condition': condition, 'batch': batch, 'pair': pair, 'k': k,
                                 'effective_k': top['effective_k'], 'common_count': top['common_count'],
                                 'jaccard': top['jaccard'], 'disagreement': top['disagreement'],
                                 'spearman': metric['spearman'], 'kendall_tau_b': metric['kendall_tau_b']})
    with (out / 'comparisons.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    disagreement_rows = []
    for condition, batches in results['conditions'].items():
        for batch, pairs in batches.items():
            for pair, metric in pairs.items():
                for ranked in metric['rank_disagreement']:
                    row = {'condition': condition, 'batch': batch, 'pair': pair, **ranked}
                    for k, top in metric['top_k'].items():
                        row[f'top_{k}_first'] = ranked['layer'] in top['selected_first']
                        row[f'top_{k}_second'] = ranked['layer'] in top['selected_second']
                    disagreement_rows.append(row)
    with (out / 'disagreement.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(disagreement_rows[0]))
        writer.writeheader(); writer.writerows(disagreement_rows)
    with (out / 'targeted_zh_enname_scores.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(targeted_rows[0]))
        writer.writeheader(); writer.writerows(targeted_rows)
    lines = [
        '# Method B MLP end-position comparison', '',
        'Scores are projected to `(layer, end)`: A/C use each task prompt’s answer position; B uses its single answer-relative position, documented as the last input token. Every comparison has 26 layers. This is descriptive because the methods used different task samples. Pilot, followup, and heldout are separate batches and were not pooled.', '',
        '## Fixed condition: A/B/C rankings at end position', '',
        '| Condition | B batch | Pair | Spearman | Kendall tau-b | k | Common layers | Jaccard | Disagreement |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for condition, batches in results['conditions'].items():
        for batch, pairs in batches.items():
            for pair, metric in pairs.items():
                for k, top in metric['top_k'].items():
                    lines.append(f"| {condition} | {batch} | {pair} | {metric['spearman']:.4f} | {metric['kendall_tau_b']:.4f} | {k} (n={top['effective_k']}) | {top['common_count']} | {top['jaccard']:.4f} | {top['disagreement']:.4f} |")
    lines += ['', '## Fixed B batch: EN vs ZH at end position', '',
              '| B batch | Spearman | Kendall tau-b | k | Common layers | Jaccard | Disagreement |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for batch, metric in results['batch_cross_condition'].items():
        for k, top in metric['top_k'].items():
            lines.append(f"| {batch} | {metric['spearman']:.4f} | {metric['kendall_tau_b']:.4f} | {k} (n={top['effective_k']}) | {top['common_count']} | {top['jaccard']:.4f} | {top['disagreement']:.4f} |")
    lines += ['', '## B matched ZH-EN-name intervention experiment', '',
              'The refreshed Method B branch has a separate 79-pair ZH-EN-name MLP experiment at layers 23–25 and the last input token. It records signed changes in candidate-answer logit margin after patching. These values are not the nonnegative 26-layer `ComponentScores` importance scores used above, so they are presented separately and do not enter A/B/C Top-k overlap.', '',
              '| Layer | Intervention | EN mean | ZH mean | ZH-EN-name mean | Mixed − ZH mean [95% CI] |',
              '|---|---|---:|---:|---:|---:|']
    for layer in ('mlp23', 'mlp24', 'mlp25'):
        for intervention in ('zero_on_clean', 'corrupted_on_clean', 'clean_on_corrupted'):
            row = targeted['score'][layer][intervention]
            diff = row['mixed_minus_zh']
            lines.append(f"| {layer} | {intervention} | {row['en']['mean']:+.3f} | {row['zh']['mean']:+.3f} | {row['zh_enname']['mean']:+.3f} | {diff['mean']:+.3f} [{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}] |")
    lines += ['', 'For `corrupted_on_clean`, positive means the patch lowered the clean candidate’s margin; negative means it raised that margin. At layers 23–25, ZH is positive while ZH-EN-name is negative. The paired mixed-minus-ZH intervals exclude zero for all three layers. The source summary also reports `clean_on_corrupted`, where the sign definition is reversed; see its `definition` field for exact interpretation.', '',
              'The fixed 20-pair generation check reports zero specified-answer flips after each listed MLP intervention. The `targeted_zh_enname_scores.csv` file contains all 45 condition/intervention/layer statistics, including the original confidence intervals. These end-only data still cannot yield a six-role distribution: IO, S1, S2, place, and object positions were not scored by this MLP experiment.', '',
              'Top-k intersection details and full layer rank differences for the 26-layer batches are in `metrics.json`; a flat component-by-component list is in `disagreement.csv`. Inputs and SHA-256 hashes are in `manifest.json`. Scores are not averaged across batches.', '']
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/evaluate_method_b_mlp_end.yaml')
    print(run(parser.parse_args().config.resolve()))

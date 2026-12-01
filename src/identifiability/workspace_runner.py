"""Single YAML entry point for sequential method runs or existing-result evaluation."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _script(name):
    path = ROOT / 'scripts' / name
    spec = importlib.util.spec_from_file_location(name.removesuffix('.py'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _path(value, base=ROOT):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reserve(cfg):
    output = cfg['output']
    root = _path(output['root'])
    root.mkdir(parents=True, exist_ok=True)
    name = re.sub(r'[^A-Za-z0-9_-]+', '_', str(output['name'])).strip('_') or 'workspace'
    stem = f"{name}_{datetime.now(timezone.utc):%Y%m%dT%H%MZ}"
    index = 1
    while True:
        directory = root / (stem if index == 1 else f'{stem}_{index:02d}')
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            index += 1


def _csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _source(spec, input_dir):
    return {key: str(_path(value, ROOT if str(value).startswith('src/') else input_dir))
            for key, value in spec.items()}


def _compare_rows(metrics, context):
    rows = []
    for k, top in metrics['top_k'].items():
        rows.append({**context, 'k': k, 'effective_k': top['effective_k'],
                     'jaccard': top['jaccard'], 'common_count': top['common_count'],
                     'disagreement': top['disagreement'], 'spearman': metrics['spearman'],
                     'kendall_tau_b': metrics['kendall_tau_b']})
    return rows


def _component_rows(method, condition, data, series='full'):
    unit = data['unit']
    for (layer, position), score in sorted(data['scores'].items()):
        yield dict(method=method, condition=condition, series=series, layer=layer,
                   token_position=position if unit == 'mlp_layer_token' else '',
                   head=position if unit == 'attention_head' else '',
                   semantic_position='', unit=unit, score=score,
                   score_definition='importance' if unit == 'mlp_layer_token' else 'head_recovery')


def _evaluate(cfg, directory, input_dir):
    existing = _script('evaluate_existing_multilingual.py')
    bend = _script('evaluate_method_b_mlp_end.py')
    selected, conditions = cfg['methods'], cfg['conditions']
    roles, ks, sources = cfg['roles'], cfg['top_k'], cfg['sources']
    data, b_data, provenance = {}, {}, {}
    for method in selected:
        if method in ('A', 'C'):
            for condition in conditions:
                spec = {'format': 'component_scores',
                        'expected_method': 'attribution_graph' if method == 'A' else 'integrated_gradients',
                        'position_alignment': 'absolute',
                        'sources': {condition: _source(sources[method][condition], input_dir)}}
                data[method, condition] = existing.load_source(method, condition, spec, roles)
                provenance[f'{method}/{condition}'] = data[method, condition]['provenance']
        elif method == 'B':
            for condition in conditions:
                head = sources['B']['head'].get(condition)
                if head:
                    spec = {'format': 'head_scores', 'sources': {condition: _source(head, input_dir)}}
                    data['B', condition] = existing.load_source('B', condition, spec, roles)
                    provenance[f'B/head/{condition}'] = data['B', condition]['provenance']
            for batch, conditions_map in sources['B']['mlp_end'].items():
                for condition in conditions:
                    if condition not in conditions_map:
                        continue
                    b_data[batch, condition] = bend.load_end_scores('B', condition,
                        _source(conditions_map[condition], input_dir))
                    provenance[f'B/{batch}/{condition}'] = b_data[batch, condition]['provenance']

    language_root = directory / 'fixed_language'
    method_root = directory / 'fixed_method'
    language_root.mkdir(); method_root.mkdir()
    all_summary = {'fixed_language': {}, 'fixed_method': {}}
    for condition in conditions:
        folder = language_root / condition
        folder.mkdir()
        components, summary_rows, rank_rows, comparisons = [], [], [], {}
        for method in selected:
            if (method, condition) in data:
                components.extend(_component_rows(method, condition, data[method, condition]))
        for (batch, c), source in b_data.items():
            if c == condition:
                for (layer, _), score in sorted(source['scores'].items()):
                    components.append(dict(method='B', condition=condition, series=batch, layer=layer,
                        token_position=source['position'], head='', semantic_position='end',
                        unit='mlp_layer_token', score=score, score_definition='importance'))
        if condition == 'zh_enname' and 'B' in selected:
            path = _path(sources['B']['targeted_zh_enname'], input_dir)
            targeted = json.loads(path.read_text())
            provenance['B/targeted_zh_enname'] = {'path': str(path), 'sha256': _hash(path)}
            for layer, interventions in targeted['score'].items():
                for intervention, entries in interventions.items():
                    row = entries['zh_enname']
                    components.append(dict(method='B', condition=condition, series='targeted_79_pairs',
                        layer=int(layer.removeprefix('mlp')), token_position='', head='',
                        semantic_position='end', unit='mlp_layer_token', score=row['mean'],
                        score_definition=f'signed_patch_effect_{intervention}',
                        ci95_low=row['ci95'][0], ci95_high=row['ci95'][1]))
            (folder/'targeted_zh_enname.json').write_text(json.dumps(targeted, ensure_ascii=False, indent=2)+'\n')
            comparisons['B_targeted_status'] = 'signed intervention effects at layers 23-25; no compatible 26-layer importance ranking'
        if ('A', condition) in data and ('C', condition) in data:
            comparisons['A_vs_C_full_grid'] = existing.compare_scores(
                data['A', condition]['scores'], data['C', condition]['scores'], ks)
        for (batch, c), source in b_data.items():
            if c != condition: continue
            for method in ('A', 'C'):
                if (method, condition) not in data: continue
                axis = {(layer, 'end'): score for (layer, role), score in data[method, condition]['semantic'].items() if role == 'end'}
                comparisons[f'{method}_vs_B_{batch}_end'] = bend.compare(axis, source['scores'], ks)
            if ('A', condition) in data and ('C', condition) in data:
                axis_a = {(layer, 'end'): score for (layer, role), score in data['A', condition]['semantic'].items() if role == 'end'}
                axis_c = {(layer, 'end'): score for (layer, role), score in data['C', condition]['semantic'].items() if role == 'end'}
                comparisons['A_vs_C_end'] = bend.compare(axis_a, axis_c, ks)
        for name, metric in comparisons.items():
            if not isinstance(metric, dict): continue
            summary_rows.extend(_compare_rows(metric, {'condition': condition, 'comparison': name}))
            for row in metric['rank_disagreement']:
                rank_rows.append({'condition': condition, 'comparison': name, **row})
        _csv(folder/'layer_token_scores.csv', components)
        _csv(folder/'comparisons.csv', summary_rows)
        _csv(folder/'disagreement.csv', rank_rows)
        (folder/'comparisons.json').write_text(json.dumps(comparisons, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        all_summary['fixed_language'][condition] = {k: (v.get('spearman') if isinstance(v, dict) else v) for k, v in comparisons.items()}

    for method in selected:
        folder = method_root / method
        folder.mkdir()
        role_rows, semantic_rows, head_role_rows, cross = [], [], [], {}
        for condition in conditions:
            source = data.get((method, condition))
            if source is None: continue
            for role in roles:
                role_rows.append(dict(method=method, condition=condition, role=role,
                    observed=role in source['role_magnitude'], magnitude=source['role_magnitude'].get(role),
                    share=source['role_share'].get(role), scope=source['role_scope']))
            for (layer, role), score in (source['semantic'] or {}).items():
                semantic_rows.append(dict(method=method, condition=condition, layer=layer, role=role, score=score))
            if method == 'B':
                head_path = _path(sources['B']['head'][condition]['scores'], input_dir)
                head_doc = json.loads(head_path.read_text())
                for head, measured in head_doc['per_position'].items():
                    for role, score in measured.items():
                        head_role_rows.append(dict(condition=condition, head=head, role=role, score=score,
                                                   scope='selected_heads_only'))
        if method == 'B':
            for (batch, condition), source in b_data.items():
                for (layer, _), score in sorted(source['scores'].items()):
                    semantic_rows.append(dict(method='B', condition=condition, layer=layer,
                        role='end', score=score, series=batch, score_definition='importance'))
            if 'zh_enname' in conditions:
                targeted_path = _path(sources['B']['targeted_zh_enname'], input_dir)
                targeted = json.loads(targeted_path.read_text())
                for layer, interventions in targeted['score'].items():
                    for intervention, measured in interventions.items():
                        semantic_rows.append(dict(method='B', condition='zh_enname',
                            layer=int(layer.removeprefix('mlp')), role='end',
                            score=measured['zh_enname']['mean'], series='targeted_79_pairs',
                            score_definition=f'signed_patch_effect_{intervention}'))
        for i, first in enumerate(conditions):
            for second in conditions[i+1:]:
                a, b = data.get((method, first)), data.get((method, second))
                if a is None or b is None: continue
                cross[f'{first}_vs_{second}'] = existing.compare_scores(
                    a['semantic'] if a['semantic'] is not None else a['scores'],
                    b['semantic'] if b['semantic'] is not None else b['scores'], ks)
        _csv(folder/'role_distributions.csv', role_rows)
        _csv(folder/'layer_role_scores.csv', semantic_rows)
        if method == 'B': _csv(folder/'head_role_scores.csv', head_role_rows)
        (folder/'cross_language.json').write_text(json.dumps(cross, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        if method == 'B':
            (folder/'role_coverage.md').write_text('B head scores have only measured io/s1/s2/end roles on selected heads. B MLP results measure end only; the targeted ZH-EN-name file is a signed intervention experiment.\n')
        all_summary['fixed_method'][method] = {k: v['spearman'] for k, v in cross.items()}
    return all_summary, provenance


def _run_methods(cfg, directory):
    from identifiability.method_runner import run_method_config
    records = []
    for method in cfg['methods']:
        for condition in cfg['conditions']:
            task = _path(cfg['run_methods']['tasks'][condition])
            run_name = f"{cfg['output']['name']}_{condition}"
            if method == 'A':
                out = directory/'method_runs'/f'A_{condition}'
                params = cfg['run_methods']['A']
                command = [sys.executable, str(ROOT/'scripts/run_full.py'), '--task', str(task),
                           '--out_dir', str(out), '--clt', str(params['clt']),
                           '--max_feature_nodes', str(params['max_feature_nodes']),
                           '--batch_size', str(params['batch_size'])]
                subprocess.run(command, cwd=ROOT, check=True)
                scores = out/'scores_attribution_graph.json'
            else:
                run_cfg = dict(run_name=run_name,
                               method='activation_patching' if method == 'B' else 'integrated_gradients',
                               task_file=str(task), output_root=str(directory/'method_runs'),
                               params=cfg['run_methods'][method])
                config_file = directory/f'run_{method}_{condition}.yaml'
                config_file.write_text(yaml.safe_dump(run_cfg, sort_keys=False))
                scores = run_method_config(config_file)['scores_file']
            records.append({'method': method, 'condition': condition, 'task': str(task), 'scores': str(scores)})
    (directory/'method_runs.json').write_text(json.dumps(records, ensure_ascii=False, indent=2)+'\n')
    return {'method_runs': records}, {}


def run_workspace(config_path):
    config_file = _path(config_path)
    cfg = yaml.safe_load(config_file.read_text(encoding='utf-8'))
    if not cfg['methods'] or any(m not in ('A', 'B', 'C') for m in cfg['methods']) or len(set(cfg['methods'])) != len(cfg['methods']):
        raise ValueError('methods must select A, B, C without duplicates')
    if not cfg['conditions'] or any(c not in ('en', 'zh', 'zh_enname') for c in cfg['conditions']):
        raise ValueError('conditions must select en, zh, zh_enname')
    input_dir = _path(cfg['input_dir'])
    if not input_dir.is_dir(): raise FileNotFoundError(input_dir)
    directory = _reserve(cfg)
    (directory/'config_used.yaml').write_bytes(config_file.read_bytes())
    if cfg['mode'] == 'evaluate_existing':
        summary, provenance = _evaluate(cfg, directory, input_dir)
    elif cfg['mode'] == 'run_methods':
        summary, provenance = _run_methods(cfg, directory)
    else:
        raise ValueError('mode must be evaluate_existing or run_methods')
    (directory/'manifest.json').write_text(json.dumps({'mode': cfg['mode'], 'config_sha256': _hash(config_file),
        'runner_sha256': _hash(Path(__file__)),
        'evaluation_script_sha256': {name: _hash(ROOT/'scripts'/name) for name in
            ('evaluate_existing_multilingual.py', 'evaluate_method_b_mlp_end.py')},
        'input_dir': str(input_dir), 'methods': cfg['methods'], 'conditions': cfg['conditions'],
        'sources': provenance}, ensure_ascii=False, indent=2)+'\n')
    (directory/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    if cfg['mode'] == 'evaluate_existing':
        lines = ['# Multilingual workspace results', '',
                 '## Fixed language', '',
                 'Each condition folder has component-level layer/token scores, pairwise comparison metrics, and rank disagreements. A/C full grids are compared directly; B 26-layer end scores are compared with the A/C end projection for EN and ZH, with batches kept separate. ZH-EN-name B targeted patch effects are stored separately because their signed 3-layer measure is different.', '',
                 '## Fixed method', '',
                 'A/C provide six-role distributions and layer×role scores. B head results provide the measured io/s1/s2/end distribution on selected heads; B MLP results provide end-role scores only. The condition comparisons are descriptive because the source tasks differ.', '',
                 'Input hashes and the exact YAML are in manifest.json and config_used.yaml.', '']
        (directory/'README.md').write_text('\n'.join(lines), encoding='utf-8')
    return directory

"""Descriptive evaluation of existing multilingual scores; never loads a model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import kendalltau, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite input score")
    return value


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def label(key):
    return "/".join(map(str, key))


def compare_scores(a, b, ks):
    """Compare identical coordinate sets; unobserved entries are never zero-filled."""
    if not a or set(a) != set(b):
        raise ValueError("Comparison requires equal, nonempty component grids")
    keys = sorted(a)
    x, y = [a[k] for k in keys], [b[k] for k in keys]
    variable = len(set(x)) > 1 and len(set(y)) > 1
    order_a = sorted(keys, key=lambda k: (-a[k], k))
    order_b = sorted(keys, key=lambda k: (-b[k], k))
    ranks_a = dict(zip(keys, rankdata(-np.asarray(x), method="average")))
    ranks_b = dict(zip(keys, rankdata(-np.asarray(y), method="average")))
    top = {}
    for k in ks:
        n = min(k, len(keys))
        sa, sb = set(order_a[:n]), set(order_b[:n])
        jac = len(sa & sb) / len(sa | sb)
        top[str(k)] = {
            "effective_k": n, "jaccard": jac, "disagreement": 1 - jac,
            "common_count": len(sa & sb),
            "common": [label(u) for u in sorted(sa & sb)],
            "only_first": [label(u) for u in order_a[:n] if u not in sb],
            "only_second": [label(u) for u in order_b[:n] if u not in sa],
            "boundary_tie_first": sum(v == a[order_a[n - 1]] for v in x),
            "boundary_tie_second": sum(v == b[order_b[n - 1]] for v in y),
        }
    return {
        "n_components": len(keys),
        "spearman": float(spearmanr(x, y).statistic) if variable else None,
        "kendall_tau_b": float(kendalltau(x, y, variant="b").statistic) if variable else None,
        "undefined_reason": None if variable else "constant_score_vector",
        "top_k": top,
        "rank_disagreement": [
            {"component": label(u), "score_first": a[u], "score_second": b[u],
             "rank_first": float(ranks_a[u]), "rank_second": float(ranks_b[u]),
             "absolute_rank_difference": float(abs(ranks_a[u] - ranks_b[u]))}
            for u in sorted(keys, key=lambda u: (-abs(ranks_a[u] - ranks_b[u]), u))
        ],
    }


def semantic_grid(scores, task, role_maps, roles):
    """Aggregate only when every prompt has the same role positions."""
    prompts = task["prompts"]
    if not prompts or len({p['id'] for p in prompts}) != len(prompts):
        raise ValueError("Empty task or duplicate prompt IDs")
    if set(role_maps) != {p['id'] for p in prompts}:
        raise ValueError("Role sidecar IDs differ from task IDs")
    reference = None
    for prompt in prompts:
        mapping = {
            role: tuple(sorted(set([prompt['answer_position']] if role == 'end'
                                   else role_maps[prompt['id']].get(role, []))))
            for role in roles
        }
        if any(not positions for positions in mapping.values()):
            raise ValueError("Missing semantic role positions")
        if reference is not None and mapping != reference:
            raise ValueError("Role positions vary by prompt: per-prompt scores are required")
        reference = mapping
    layers = task['component_scope']['layers']
    result = {}
    for layer in layers:
        for role, positions in reference.items():
            if any((layer, pos) not in scores for pos in positions):
                raise ValueError("Role refers to an unmeasured component")
            result[(layer, role)] = sum(scores[(layer, p)] for p in positions) / len(positions)
    return result


def load_source(method, condition, spec, roles):
    files = {key: (ROOT / value).resolve() for key, value in spec['sources'][condition].items()}
    doc = read_json(files['scores'])
    record = {"method": method, "condition": condition,
              "provenance": {k: fingerprint(p) for k, p in files.items()}}
    if spec['format'] == 'component_scores':
        if doc['method'] != spec['expected_method'] or doc['unit'] != 'mlp_layer_token':
            raise ValueError("Unexpected method or component unit")
        task = read_json(files['task'])
        if doc['model_name'] != task['model_name'] or doc['metric'] != task['metric']:
            raise ValueError("Model/metric mismatch between scores and task")
        declared = doc.get('method_params', {}).get('position_alignment')
        if spec['position_alignment'] != 'absolute' or declared not in (None, 'absolute'):
            raise ValueError("This role projection requires absolute token positions")
        scores = {}
        for row in doc['component_scores']:
            key = (int(row['layer']), int(row['token_position']))
            value = finite(row['score'])
            if key in scores or value < 0:
                raise ValueError("Duplicate component or negative component importance")
            scores[key] = value
        scope = task['component_scope']
        if set(scores) != set(itertools.product(scope['layers'], scope['token_positions'])):
            raise ValueError("Scores do not cover the task's component grid exactly")
        semantic = semantic_grid(scores, task, read_json(files['roles']), roles)
        record.update(unit='mlp_layer_token', scores=scores, semantic=semantic, task=task,
                      model=doc['model_name'], metric=doc['metric'],
                      role_scope='all_MLP_layers; mean over role tokens',
                      role_magnitude={r: float(np.mean([v for (l, role), v in semantic.items() if role == r])) for r in roles},
                      n_prompts=len(task['prompts']), method_params=doc.get('method_params', {}))
    elif spec['format'] == 'head_scores':
        if doc['lang'] != condition:
            raise ValueError("Head score condition mismatch")
        scores = {}
        for key, value in doc['all_pos'].items():
            match = re.fullmatch(r'L(\d+)H(\d+)', key)
            if not match:
                raise ValueError(f"Invalid head key: {key}")
            unit = tuple(map(int, match.groups()))
            if unit in scores:
                raise ValueError("Duplicate head")
            scores[unit] = finite(value)
        if set(scores) != set(itertools.product(range(doc['n_layers']), range(doc['n_heads']))):
            raise ValueError("Incomplete all-position head score grid")
        per_pos = doc['per_position']
        if not per_pos or set(per_pos) != set(doc['top_heads']):
            raise ValueError("Selected-head role data differs from top_heads")
        observed = set(next(iter(per_pos.values())))
        if not observed.issubset(roles) or any(set(row) != observed for row in per_pos.values()):
            raise ValueError("Inconsistent measured roles among selected heads")
        for head in per_pos:
            if head not in doc['all_pos']:
                raise ValueError("Selected head not in full score grid")
        record.update(unit='attention_head', scores=scores, semantic=None, task=None,
                      role_scope='condition-specific selected top heads ONLY; missing roles unmeasured',
                      role_magnitude={r: float(np.mean([abs(finite(row[r])) for row in per_pos.values()])) for r in roles if r in observed},
                      role_signed_mean={r: float(np.mean([finite(row[r]) for row in per_pos.values()])) for r in roles if r in observed},
                      selected_heads=list(per_pos), n_prompts=doc['n'],
                      model=None, metric='normalized_denoising_recovery')
    else:
        raise ValueError(f"Unsupported format: {spec['format']}")
    total = sum(record['role_magnitude'].values())
    record['role_share'] = {r: value / total if total else None for r, value in record['role_magnitude'].items()}
    return record


def write_csv(path, rows):
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def reserve_directory(root):
    root.mkdir(parents=True, exist_ok=True)
    stem = datetime.now(timezone.utc).strftime('%Y%m%dT%H%MZ')
    suffix = 1
    while True:
        path = root / (stem if suffix == 1 else f'{stem}_{suffix:02d}')
        try:
            path.mkdir()
            return path
        except FileExistsError:
            suffix += 1


def markdown_report(result, ks):
    def fmt(v):
        return 'N/A' if v is None else f'{v:.4f}'
    lines = ['# 现有多语言结果评估', '',
             '本次只读取现有结果，未重跑归因。不同方法的数据不同，全部结论均为描述性；不报告配对检验或因果效应。', '',
             '## 固定条件：方法间组件排序与重叠', '',
             'A/C 使用已有 MLP layer×token position 分数。A 的 CLT read-layer 映射与 B/C 的实际 MLP hook 并非严格等价；此处沿用已有映射。A/B、B/C 因组件类型不同而不计算重叠，不能把 N/A 解读为零重叠。', '',
             '| 条件 | 方法对 | 状态 | Spearman | Kendall tau-b |', '|---|---|---|---:|---:|']
    for row in result['within_condition']:
        m = row.get('metrics', {})
        lines.append(f"| {row['condition']} | {row['first']}/{row['second']} | {row['status']} | {fmt(m.get('spearman'))} | {fmt(m.get('kendall_tau_b'))} |")
    lines += ['', '| 条件 | 方法对 | k | Jaccard | 共同组件数 | disagreement=1−J |', '|---|---|---:|---:|---:|---:|']
    for row in result['within_condition']:
        for k, m in row.get('metrics', {}).get('top_k', {}).items():
            lines.append(f"| {row['condition']} | {row['first']}/{row['second']} | {k} | {fmt(m['jaccard'])} | {m['common_count']} | {fmt(m['disagreement'])} |")
    lines += ['', '## 固定方法：角色分数分布', '',
              'A/C：角色内 token 分数取均值，再跨层取均值；在六个角色内归一化。B：仅对各条件选出的 Top-10 头，取各角色 recovery 的绝对值均值，再在四个已测角色内归一化。B 的 place/object 未测量；其分布受各条件头选择不同的影响，不能代表全部 208 个头。负 recovery 的方向保存在 JSON/CSV 中。', '',
              '| 方法 | 条件 | io | s1 | s2 | place | object | end |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in result['sources']:
        cells = [fmt(row['role_share'].get(role)) for role in result['roles']]
        lines.append('| ' + ' | '.join([row['method'], row['condition'], *cells]) + ' |')
    lines += ['', '| 方法 | 条件对 | 角色分布总变差距离 TVD |', '|---|---|---:|']
    for row in result['role_distribution_comparisons']:
        lines.append(f"| {row['method']} | {row['first']}/{row['second']} | {fmt(row['total_variation'])} |")
    lines += ['', 'TVD = 0.5 × 各角色归一化份额差的绝对值之和；0 表示分布相同，1 表示完全分离。B 的 TVD 仅描述选定头的四角色分布。', '',
              '## 跨条件组件比较（辅助）', '',
              'A/C 比较 layer×role；B 比较全部 208 个 layer×head，按带符号 recovery 降序排序。此表不同方法使用的组件空间不同，数值不作方法优劣排名。', '',
              '| 方法 | 条件对 | 组件单位 | Spearman | Kendall tau-b | Top-10 Jaccard |', '|---|---|---|---:|---:|---:|']
    for row in result['across_conditions']:
        m = row['metrics']; j = m['top_k'].get('10', {}).get('jaccard')
        lines.append(f"| {row['method']} | {row['first']}/{row['second']} | {row['unit']} | {fmt(m['spearman'])} | {fmt(m['kendall_tau_b'])} | {fmt(j)} |")
    lines += ['', '## 口径与来源', '',
              '- Top-k 分数相同时按组件坐标排序；边界 ties 数量和完整排名差保存在 metrics.json。Spearman/Kendall 使用平均秩和 tau-b；常量向量返回 null。',
              '- 完整网格必须相同才计算组件重叠；未测量的 head/role 不补零。',
              '- A/C 保留各自的原始聚合口径，不比较原始数值大小；本报告没有重新定义或重算原始归因分数。',
              '- EN 的 B 输入明确使用 head_scores_en.json；另一个 head_scores_en_bf16.json 未混入。历史 head 文件未完整记录模型和精度，来源以文件哈希为准。',
              '- 输入文件、任务及角色文件的路径和 SHA-256 保存在 manifest.json。A 的任务来源由归档恢复，不能把后补的哈希当作原运行已经记录的证明。',
              '- 所有条件的输入均按原样使用；没有因为样本不同而过滤，也没有把相同 ID 当作相同文本。', '',
              '详细分歧组件、Top-k 交集、独有组件与完整排名差见 metrics.json。role_distributions.csv 保留归一化前的分数与 B 的带符号均值；semantic_scores.csv 保留 A/C 的 layer×role 分数。', '']
    return '\n'.join(lines)


def run(config_path):
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    ks = cfg['top_k']
    if not ks or any(type(k) is not int or k <= 0 for k in ks):
        raise ValueError('top_k must contain positive integers')
    names, conditions, roles = list(cfg['methods']), cfg['conditions'], cfg['roles']
    data = {(name, cond): load_source(name, cond, cfg['methods'][name], roles)
            for name in names for cond in conditions}
    result = dict(roles=roles, within_condition=[], across_conditions=[],
                  role_distribution_comparisons=[], sources=[])
    semantic_rows, distribution_rows, metric_rows, disagreement_rows = [], [], [], []
    for (name, cond), row in data.items():
        result['sources'].append({k: v for k, v in row.items() if k not in ('scores', 'semantic', 'task')})
        for role in roles:
            distribution_rows.append(dict(method=name, condition=cond, role=role,
                observed=role in row['role_magnitude'], magnitude_mean=row['role_magnitude'].get(role),
                share=row['role_share'].get(role), signed_mean=row.get('role_signed_mean', {}).get(role),
                scope=row['role_scope']))
        for (layer, role), score in (row['semantic'] or {}).items():
            semantic_rows.append(dict(method=name, condition=cond, layer=layer, role=role, score=score))
    for cond in conditions:
        for first, second in itertools.combinations(names, 2):
            a, b = data[first, cond], data[second, cond]
            row = dict(condition=cond, first=first, second=second)
            if a['unit'] != b['unit']:
                row.update(status='incompatible_component_units', first_unit=a['unit'], second_unit=b['unit'])
            elif (a['model'], a['metric']) != (b['model'], b['metric']):
                row.update(status='incompatible_model_or_metric')
            else:
                row.update(status='descriptive_different_inputs_allowed', metrics=compare_scores(a['scores'], b['scores'], ks))
                if a['task'] and b['task']:
                    p = {v['id']: v for v in a['task']['prompts']}
                    q = {v['id']: v for v in b['task']['prompts']}
                    row['task_a_prompt_count'] = len(p)
                    row['task_b_prompt_count'] = len(q)
                    row['identical_prompt_records_by_id'] = sum(p[k] == q[k] for k in p.keys() & q.keys())
            result['within_condition'].append(row)
    for name in names:
        for first, second in itertools.combinations(conditions, 2):
            a, b = data[name, first], data[name, second]
            result['across_conditions'].append(dict(method=name, first=first, second=second,
                unit='mlp_layer_role' if a['semantic'] is not None else a['unit'],
                metrics=compare_scores(a['semantic'] if a['semantic'] is not None else a['scores'],
                                       b['semantic'] if b['semantic'] is not None else b['scores'], ks)))
            if set(a['role_share']) != set(b['role_share']):
                raise ValueError('Role distributions have different coverage; cannot compare')
            observed = list(a['role_share'])
            valid = all(a['role_share'][r] is not None and b['role_share'][r] is not None for r in observed)
            result['role_distribution_comparisons'].append(dict(method=name, first=first, second=second,
                measured_roles=observed, scope=a['role_scope'],
                total_variation=sum(abs(a['role_share'][r]-b['role_share'][r]) for r in observed)/2 if valid else None))
    for group in ('within_condition', 'across_conditions'):
        for row in result[group]:
            common = {k: v for k, v in row.items() if k != 'metrics'}
            metrics = row.get('metrics', {})
            for k, top in metrics.get('top_k', {'': {}}).items():
                metric_rows.append(dict(comparison_group=group, **common, k=k,
                    spearman=metrics.get('spearman'), kendall_tau_b=metrics.get('kendall_tau_b'),
                    jaccard=top.get('jaccard'), common_count=top.get('common_count'),
                    disagreement=top.get('disagreement')))
            top_k = metrics.get('top_k', {})
            for component in metrics.get('rank_disagreement', []):
                record = dict(comparison_group=group, **common, **component)
                for k, top in top_k.items():
                    key = component['component']
                    record[f'top_{k}_first'] = key in top.get('common', []) or key in top.get('only_first', [])
                    record[f'top_{k}_second'] = key in top.get('common', []) or key in top.get('only_second', [])
                disagreement_rows.append(record)
    out = reserve_directory((ROOT / cfg['output_root']).resolve())
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), config=fingerprint(config_path),
                    script=fingerprint(Path(__file__).resolve()), sources=result['sources'],
                    interpretation='descriptive; input datasets differ; no paired inference')
    for name, content in [('manifest.json', manifest), ('metrics.json', result)]:
        (out/name).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    (out/'report.md').write_text(markdown_report(result, ks), encoding='utf-8')
    (out/'config_used.yaml').write_text(config_path.read_text(encoding='utf-8'), encoding='utf-8')
    write_csv(out/'comparisons.csv', metric_rows)
    write_csv(out/'disagreement.csv', disagreement_rows)
    write_csv(out/'role_distributions.csv', distribution_rows)
    write_csv(out/'semantic_scores.csv', semantic_rows)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/evaluate_existing_multilingual.yaml')
    print(run(parser.parse_args().config.resolve()))

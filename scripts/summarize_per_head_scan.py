"""Summarize an exploratory paired EN/ZH per-head scan."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def summarize(path: Path) -> None:
    rows = [json.loads(line) for line in path.open() if line.strip()]
    meta = json.loads(path.with_suffix('.meta.json').read_text())
    n_expected = len(meta['ids']) * 2 * len(meta['layers']) * meta['n_heads'] * 2
    if len(rows) != n_expected:
        raise ValueError(f'Incomplete scan: {len(rows)} rows; expected {n_expected}')
    keys = [(r['source_id'], r['language'], r['layer'], r['head'], r['direction']) for r in rows]
    if len(set(keys)) != n_expected:
        raise ValueError('Duplicate or missing per-sample records')
    groups = defaultdict(list)
    for row in rows:
        groups[(row['language'], row['direction'], row['layer'], row['head'])].append(row)
    results = []
    for (lang, direction, layer, head), group in groups.items():
        effects = [r['effect'] for r in group]
        flips = [r['baseline_recipient_argmax_id'] != r['patched_argmax_id'] for r in group]
        margin_cross = []
        for r in group:
            base = r['clean_margin'] if direction == 'damage' else r['corrupted_margin']
            margin_cross.append((base > 0) != (r['patched_margin'] > 0))
        results.append({
            'language': lang, 'direction': direction, 'layer': layer, 'head': head,
            'n': len(group), 'mean_effect': mean(effects), 'median_effect': median(effects),
            'positive_fraction': mean(x > 0 for x in effects),
            'argmax_change_count': sum(flips), 'margin_sign_change_count': sum(margin_cross),
        })
    print(f'Validated {len(rows)} rows, {len(meta["ids"])} paired samples, '
          f'{len(meta["layers"])} layers x {meta["n_heads"]} heads')
    for lang in ('en', 'zh'):
        for direction in ('damage', 'recovery'):
            selected = [r for r in results if r['language'] == lang and r['direction'] == direction]
            selected.sort(key=lambda r: r['mean_effect'], reverse=True)
            print(f'\n{lang} {direction} top 12:')
            for r in selected[:12]:
                print(f'L{r["layer"]:02d}H{r["head"]} mean={r["mean_effect"]:+.4f} '
                      f'median={r["median_effect"]:+.4f} positive={r["positive_fraction"]:.2f} '
                      f'argmax={r["argmax_change_count"]}/{r["n"]} '
                      f'margin_cross={r["margin_sign_change_count"]}/{r["n"]}')
    for direction in ('damage', 'recovery'):
        by_key = {(r['language'], r['layer'], r['head']): r for r in results if r['direction'] == direction}
        common = []
        for layer in meta['layers']:
            for head in range(meta['n_heads']):
                en = by_key[('en', layer, head)]
                zh = by_key[('zh', layer, head)]
                common.append((min(en['mean_effect'], zh['mean_effect']), layer, head, en, zh))
        common.sort(reverse=True)
        print(f'\nShared-ranking {direction} (min EN/ZH mean; exploratory):')
        for score, layer, head, en, zh in common[:12]:
            print(f'L{layer:02d}H{head} min={score:+.4f} '
                  f'EN={en["mean_effect"]:+.4f} ZH={zh["mean_effect"]:+.4f} '
                  f'argmax EN/ZH={en["argmax_change_count"]}/{zh["argmax_change_count"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    summarize(parser.parse_args().path)

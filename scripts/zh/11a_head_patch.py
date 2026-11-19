"""按注意力头做 denoising patching：定位 IOI 的 head 级回路。

与 CLT 归因图完全独立——这里直接 hook blocks.{l}.attn.hook_z，
把 clean 的某头输出换进 corrupted，测恢复度：

    recovery = (ld_patch - ld_corr) / (ld_clean - ld_corr)
    1.0 = 该头足以恢复答案；0 = 无关；负 = 反向

两阶段：
  PHASE 1  全部位置、共 n_layers × n_heads 个头 → head 级重要性
  PHASE 2  top 头 × 角色位置组（io / s1 / s2 / end）→ 定位该头在哪写答案

输出 head_scores.json，供 11b 做三方比较。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "zh"))
from common import (LANG, answer_tokens, build_pairs, load_model,  # noqa: E402
                    render, single_id)

BASE = ROOT / "artifacts" / "crosslingual"
N = 100


def zz_record(r: dict) -> dict:
    tail = r["id"].rsplit("_", 1)[-1]
    return dict(r, id=f"zh_enname_{tail}", place=0, obj=0)


def get_recs(lang: str) -> list[dict]:
    if lang == "zh_enname":
        return [zz_record(r) for r in build_pairs("en", n=N, seed=0)]
    return build_pairs(lang, n=N, seed=0)


def batch_ld(logits: torch.Tensor, pos: int, gid: torch.Tensor, bid: torch.Tensor):
    rows = torch.arange(logits.shape[0], device=logits.device)
    return (logits[rows, pos, gid] - logits[rows, pos, bid]).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["en", "zh", "zh_enname"])
    ap.add_argument("--top_heads", type=int, default=10)
    ap.add_argument("--batch", type=int, default=100)
    a = ap.parse_args()

    model, tok = load_model()
    L, H = model.cfg.n_layers, model.cfg.n_heads
    print(f"{L} 层 × {H} 头 = {L * H} 个头；d_head={model.cfg.d_head}")

    recs = get_recs(a.lang)[: a.batch]
    n = len(recs)
    clean = [render(a.lang, r) for r in recs]
    corr = [render(a.lang, r, corrupted=True) for r in recs]

    ct = model.to_tokens(clean, prepend_bos=True)
    kt = model.to_tokens(corr, prepend_bos=True)
    assert ct.shape == kt.shape, "clean/corrupted 长度不一致"
    T = int(ct.shape[-1])
    pos = T - 1

    gid = torch.tensor([single_id(tok, answer_tokens(a.lang, r)[0]) for r in recs])
    bid = torch.tensor([single_id(tok, answer_tokens(a.lang, r)[1]) for r in recs])

    with torch.inference_mode():
        ld_clean = batch_ld(model(ct, return_type="logits"), pos, gid, bid).cpu()
        ld_corr = batch_ld(model(kt, return_type="logits"), pos, gid, bid).cpu()
        span = ld_clean - ld_corr
        keep = span.abs() > 1e-3
        print(f"有效样本 {int(keep.sum())}/{n}；"
              f"clean={ld_clean[keep].mean():+.2f} corr={ld_corr[keep].mean():+.2f}")

        # ---------- PHASE 1：全部位置 ----------
        print("\nPHASE 1：全部位置的头级 patching", flush=True)
        scores: dict[str, float] = {}
        for l in range(L):
            hook = f"blocks.{l}.attn.hook_z"
            _, cc = model.run_with_cache(kt, names_filter=lambda nm: nm == hook)
            _, ck = model.run_with_cache(ct, names_filter=lambda nm: nm == hook)
            src, base = ck[hook], cc[hook]
            for h in range(H):
                def fn(act, hook=None, _s=src, _h=h):
                    out = act.clone()
                    out[:, :, _h, :] = _s[:, :, _h, :]
                    return out
                lg = model.run_with_hooks(
                    kt, return_type="logits", fwd_hooks=[(hook, fn)])
                d = batch_ld(lg, pos, gid, bid).cpu()
                rec = ((d - ld_corr) / span)[keep]
                scores[f"L{l}H{h}"] = float(rec.mean())
            if l % 5 == 0:
                print(f"  layer {l} done", flush=True)

    ranked = sorted(scores, key=lambda k: -scores[k])
    print(f"\n{'-'*60}\ntop-15 头（全位置，recovery）")
    for k in ranked[:15]:
        print(f"  {k:>8}  {scores[k]:+.3f}")
    print("\n最低 5 个：")
    for k in ranked[-5:]:
        print(f"  {k:>8}  {scores[k]:+.3f}")

    # ---------- PHASE 2：位置分解 ----------
    print(f"\nPHASE 2：top-{a.top_heads} 头 × 位置组", flush=True)
    roles_f = BASE / f"roles_{a.lang}.json"
    roles = json.loads(roles_f.read_text(encoding="utf-8"))
    first = next(iter(roles.values()))
    groups = {g: first[g][0] for g in ("io", "s1", "s2") if first.get(g)}
    groups["end"] = pos
    print(f"  位置组：{groups}")

    per_pos: dict[str, dict[str, float]] = {}
    with torch.inference_mode():
        for key in ranked[: a.top_heads]:
            l = int(key[1 : key.index("H")])
            h = int(key[key.index("H") + 1 :])
            hook = f"blocks.{l}.attn.hook_z"
            _, cc = model.run_with_cache(kt, names_filter=lambda nm: nm == hook)
            _, ck = model.run_with_cache(ct, names_filter=lambda nm: nm == hook)
            src = ck[hook]
            row = {}
            for g, p in groups.items():
                def fn(act, hook=None, _s=src, _h=h, _p=p):
                    out = act.clone()
                    out[:, _p, _h, :] = _s[:, _p, _h, :]
                    return out
                lg = model.run_with_hooks(
                    kt, return_type="logits", fwd_hooks=[(hook, fn)])
                d = batch_ld(lg, pos, gid, bid).cpu()
                row[g] = float(((d - ld_corr) / span)[keep].mean())
            per_pos[key] = row
            print(f"  {key:>8} " + "  ".join(f"{g}={v:+.3f}" for g, v in row.items()),
                  flush=True)

    out = BASE / f"head_scores_{a.lang}.json"
    out.write_text(json.dumps(dict(
        lang=a.lang, n=int(keep.sum()), n_layers=L, n_heads=H,
        ld_clean=float(ld_clean[keep].mean()), ld_corr=float(ld_corr[keep].mean()),
        all_pos=scores, top_heads=ranked[: a.top_heads], per_position=per_pos,
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()

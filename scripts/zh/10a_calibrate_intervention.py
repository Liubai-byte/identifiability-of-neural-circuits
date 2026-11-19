"""校准 feature_intervention：确定参数顺序 + 找出真正能传到输出的层。

activations 形状 [n_layers, n_pos, d_feature]（无 batch 维）。
在多个层上分别测恒等 / 消融，只有当"恒等≈0 且 消融≠0"时才说明
（a）参数顺序正确，（b）该层确实影响输出。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "zh"))
from common import build_pairs, answer_tokens, render, single_id  # noqa: E402

TEST_LAYERS = [0, 5, 10, 14, 16, 17, 20, 24, 25]


def ld(logits, pos, good, bad):
    return float((logits[0, pos, good] - logits[0, pos, bad]).float().cpu())


def main():
    from circuit_tracer.replacement_model import ReplacementModel
    from transformers import AutoTokenizer

    print("加载 ...", flush=True)
    rm = ReplacementModel.from_pretrained(
        "google/gemma-2-2b", "mntss/clt-gemma-2-2b-426k", dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained("models/gemma-2-2b", local_files_only=True)

    rec = build_pairs("zh", n=1, seed=0)[0]
    prompt = render("zh", rec)
    good, bad = answer_tokens("zh", rec)
    gid, bid = single_id(tok, good), single_id(tok, bad)
    print(f"prompt = {prompt!r}  answer = {good!r}")

    with torch.inference_mode():
        logits, acts = rm.feature_intervention(prompt, [], return_activations=True)
        print(f"\nlogits {tuple(logits.shape)}")
        print(f"activations {tuple(acts.shape)} {acts.dtype}"
              f"   → [层, 位置, 特征]")
        n_layers, n_pos, d_feat = acts.shape
        pos = n_pos - 1
        base = ld(logits, pos, gid, bid)
        print(f"答案位置 {pos}，baseline Δ = {base:+.4f}")

        print(f"\n{'layer':>5} {'topFeat':>8} {'act':>9} "
              f"{'恒等Δ':>10} {'消融Δ':>10} {'Δact后':>10}")
        rows = []
        for layer in TEST_LAYERS:
            if layer >= n_layers:
                continue
            vec = acts[layer, pos]
            feat = int(vec.abs().argmax())
            val = float(vec[feat])
            if abs(val) < 1e-6:
                print(f"{layer:>5} {feat:>8} {val:>9.2f}  （激活≈0，跳过）")
                continue

            def run(ivs):
                lg, _ = rm.feature_intervention(prompt, ivs, return_activations=False)
                return ld(lg, pos, gid, bid) - base

            d_id = run([(layer, pos, feat, val)])
            d_ab = run([(layer, pos, feat, 0.0)])
            # 消融后再看该位置该特征的残余激活，确认干预真的生效
            _, a2 = rm.feature_intervention(prompt, [(layer, pos, feat, 0.0)],
                                            return_activations=True)
            after = float(a2[layer, pos, feat])
            print(f"{layer:>5} {feat:>8} {val:>9.2f} "
                  f"{d_id:>+10.4f} {d_ab:>+10.4f} {after:>10.2f}")
            rows.append((layer, feat, val, d_id, d_ab, after))

        good_layers = [r for r in rows if abs(r[3]) < 0.01 and abs(r[4]) > 0.01]
        print(f"\n可作为干预对象的层（恒等≈0 且 消融≠0）: "
              f"{[r[0] for r in good_layers] or '无'}")
        if not good_layers:
            print("警告：没有任何层通过。说明干预未生效或参数顺序仍然不对。")
        else:
            l, f, v, _, d, _ = max(good_layers, key=lambda r: abs(r[4]))
            print(f"效应最强：L{l} #{f}（消融 Δ = {d:+.4f}）")


if __name__ == "__main__":
    main()

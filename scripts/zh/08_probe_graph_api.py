"""只读探针：确认 (1) 归因结果落盘了什么 (2) 图对象的结构
(3) run_full.py 如何生成与保存图 (4) circuit_tracer 中 CLT / 替换模型 / 干预相关的接口。
运行后把完整输出贴回来，再据此写特征级脚本。
"""
from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
import re
from pathlib import Path

BASE = Path("artifacts/crosslingual")
KW = re.compile(r"transcoder|clt|replacement|interven|graph|feature|encode|decode|hook|attribut|patch", re.I)


def section(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def _sig(obj) -> str:
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return "(?)"


def probe_files() -> None:
    section("1. 归因结果目录里的文件")
    for run in ("run_en", "run_zh"):
        d = BASE / run
        if not d.exists():
            print(f"  {d} 不存在")
            continue
        for f in sorted(d.rglob("*")):
            if f.is_file():
                print(f"  {f}  ({f.stat().st_size / 1e6:.2f} MB)")


def probe_json() -> None:
    section("2. JSON 结构")
    for f in sorted((BASE / "run_en").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        print(f"\n{f.name}")
        if isinstance(d, dict):
            print("  顶层键:", list(d.keys()))
            cs = d.get("component_scores")
            if cs:
                print("  component_scores 条目键:", list(cs[0].keys()), f"(共 {len(cs)} 条)")
        elif isinstance(d, list) and d:
            print("  列表条目:", list(d[0].keys()) if isinstance(d[0], dict) else type(d[0]))


def probe_pt() -> None:
    section("3. .pt 图对象（若存在）")
    import torch
    files = sorted({*BASE.rglob("*.pt"), *Path("artifacts").rglob("*.pt")})
    if not files:
        print("  没有 .pt 文件：feature 级信息未落盘，需要改 run_full.py 保存图对象。")
        return
    for f in files[:5]:
        try:
            obj = torch.load(f, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"  {f}: 加载失败 {type(e).__name__}: {e}")
            continue
        print(f"\n  {f}  类型={type(obj).__name__}")
        if isinstance(obj, dict):
            for k, v in obj.items():
                print(f"    {k}: {getattr(v, 'shape', type(v).__name__)}")
        else:
            print("    属性:", [a for a in dir(obj) if not a.startswith("_")])
            for a in ("active_features", "selected_features", "adjacency_matrix", "input_tokens"):
                if hasattr(obj, a):
                    v = getattr(obj, a)
                    print(f"    {a}: {getattr(v, 'shape', type(v).__name__)}")


def probe_run_full() -> None:
    section("4. scripts/run_full.py 中与图生成 / 保存相关的行")
    pat = re.compile(r"attribute\(|to_pt|torch\.save|json\.dump|\.save|active_features|selected_features|out_dir|Graph")
    for i, line in enumerate(Path("scripts/run_full.py").read_text(encoding="utf-8").splitlines(), 1):
        if pat.search(line):
            print(f"  {i:4d}: {line}")


def probe_api() -> None:
    section("5. circuit_tracer 相关公开接口")
    import circuit_tracer
    seen = set()
    for m in pkgutil.walk_packages(circuit_tracer.__path__, "circuit_tracer."):
        try:
            mod = importlib.import_module(m.name)
        except Exception as e:
            print(f"  [跳过] {m.name}: {type(e).__name__}")
            continue
        for name, obj in vars(mod).items():
            if name.startswith("_") or not getattr(obj, "__module__", "").startswith("circuit_tracer"):
                continue
            key = f"{m.name}.{name}"
            if key in seen:
                continue
            seen.add(key)
            if inspect.isfunction(obj) and KW.search(key):
                print(f"  def {key}{_sig(obj)}")
            elif inspect.isclass(obj) and KW.search(key):
                print(f"  class {key}{_sig(obj)}")
                for mn, mo in inspect.getmembers(obj, inspect.isfunction):
                    if not mn.startswith("_") and KW.search(mn):
                        print(f"      .{mn}{_sig(mo)}")


def probe_source() -> None:
    section("6. circuit_tracer 源码中 CLT 加载 / hook / 干预的位置（最多 120 行）")
    import circuit_tracer
    root = Path(circuit_tracer.__file__).parent
    pat = re.compile(r"def (load|encode|decode|forward|replace|add_hook|run_with_hooks|intervene|patch)\w*|hook_\w+\s*=|safetensors|W_enc|W_dec")
    hits = 0
    for f in sorted(root.rglob("*.py")):
        for i, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if pat.search(line):
                print(f"  {f.relative_to(root.parent)}:{i}: {line.strip()}")
                hits += 1
                if hits >= 120:
                    return


if __name__ == "__main__":
    probe_files()
    probe_json()
    probe_pt()
    probe_run_full()
    probe_api()
    probe_source()
    print("\n探针结束。请把完整输出贴回来。")

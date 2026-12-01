#!/usr/bin/env python3
"""Method C 跨语言实验编排器。默认完整执行；可跳过昂贵的 IG 阶段。"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import DEFAULT_CONFIG

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 Method C 跨语言实验流水线")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--tag", default="full")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-ig", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    return parser.parse_args()


def run(script: str, *arguments: str) -> None:
    command = [sys.executable, str(HERE / script), *arguments]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    common = ["--config", args.config]
    run("00_build_paired_tasks.py", *common)
    run("00_precheck.py", *common)
    if not args.skip_ig:
        ig_args = [*common, "--tag", args.tag]
        if args.limit is not None:
            ig_args.extend(["--limit", str(args.limit)])
        if args.n_steps is not None:
            ig_args.extend(["--n-steps", str(args.n_steps)])
        if args.device is not None:
            ig_args.extend(["--device", args.device])
        run("01_run_ig.py", *ig_args)
    run("02_align_roles.py", *common, "--tag", args.tag)
    run("03_compare_languages.py", *common, "--tag", args.tag)
    run("04_stability.py", *common, "--tag", args.tag)
    if not args.skip_figures:
        run("05_make_figures.py", *common, "--tag", args.tag)


if __name__ == "__main__":
    main()

"""Analyze Method B activation-patching scores and token-position semantics."""
from __future__ import annotations

import argparse
import csv
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer

from identifiability.contract import ComponentScores, TaskSpec


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_heatmap(matrix: np.ndarray, layers: list[int], positions: list[int], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(matrix, aspect="auto", origin="lower", cmap="magma")
    ax.set_xticks(range(len(positions)), positions)
    ax.set_yticks(range(len(layers)), layers)
    ax.set_xlabel("Logical token position right aligned 12 final prompt token")
    ax.set_ylabel("MLP layer")
    ax.set_title("Gemma 2 2B Activation Patching Importance")
    fig.colorbar(image, ax=ax, label="Mean absolute logit-difference change")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_layer_summary(rows: list[dict], path: Path) -> None:
    layers = [row["layer"] for row in rows]
    means = [row["mean_importance"] for row in rows]
    maxima = [row["max_importance"] for row in rows]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(layers, means, marker="o", label="Mean")
    ax.plot(layers, maxima, marker="o", label="Maximum")
    ax.set_xlabel("MLP layer")
    ax.set_ylabel("Importance")
    ax.set_title("Importance by MLP Layer")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_position_summary(rows: list[dict], path: Path) -> None:
    positions = [row["token_position"] for row in rows]
    means = [row["mean_importance"] for row in rows]
    maxima = [row["max_importance"] for row in rows]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(positions, means, label="Mean", alpha=0.8)
    ax.plot(positions, maxima, color="tab:red", marker="o", label="Maximum")
    ax.set_xticks(positions)
    ax.set_xlabel("Logical token position right-aligned 12 = final prompt token")
    ax.set_ylabel("Importance")
    ax.set_title("Importance by Token Position")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_top_units(rows: list[dict], path: Path) -> None:
    plot_rows = list(reversed(rows))
    labels = [f"L{row['layer']} P{row['token_position']}" for row in plot_rows]
    values = [row["score"] for row in plot_rows]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(labels, values, color="tab:purple")
    ax.set_xlabel("Importance")
    ax.set_title("Top-20 Activation-Patching Units")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_coverage(rows: list[dict], path: Path) -> None:
    ranks = [row["rank"] for row in rows]
    coverage = [row["cumulative_coverage"] for row in rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(ranks, coverage, color="tab:blue")
    for threshold in (0.5, 0.8, 0.9, 0.95):
        ax.axhline(threshold, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Number of units retained (ranked by importance)")
    ax.set_ylabel("Cumulative score coverage")
    ax.set_ylim(0, 1.01)
    ax.set_title("Cumulative Activation-Patching Importance")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def is_punctuation(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and all(
        unicodedata.category(char).startswith(("P", "S")) for char in stripped
    )





def token_ids(tokenizer, text: str) -> list[int]:
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if tokenizer.bos_token_id is None:
        raise ValueError("Tokenizer has no BOS token")
    return [tokenizer.bos_token_id, *ids]


def inspect_position(task: TaskSpec, tokenizer, position: int) -> list[dict]:
    rows: list[dict] = []
    max_position = max(task.token_positions)
    for prompt in task.prompts:
        for variant in ("clean", "corrupted"):
            text = getattr(prompt, variant)
            ids = token_ids(tokenizer, text)
            actual_position = len(ids) - 1 - (max_position - position)
            in_range = 0 <= actual_position < len(ids)
            token_id = ids[actual_position] if in_range else None
            decoded = tokenizer.decode([token_id]) if token_id is not None else "<OUT_OF_RANGE>"
            token_piece = (
                tokenizer.convert_ids_to_tokens(token_id)
                if token_id is not None
                else "<OUT_OF_RANGE>"
            )
            rows.append(
                {
                    "prompt_id": prompt.id,
                    "variant": variant,
                    "sequence_length": len(ids),
                    "answer_position": actual_position,
                    "task_answer_position": prompt.answer_position,
                    "position": position,
                    "token_id": token_id,
                    "token_piece": token_piece,
                    "decoded_token": repr(decoded),
                    "is_last_prompt_token": in_range and actual_position == len(ids) - 1,
                    "is_answer_position": in_range and actual_position == len(ids) - 1,
                    "is_padding": token_id is not None and token_id == tokenizer.pad_token_id,
                    "is_punctuation_or_symbol": is_punctuation(decoded),
                }
            )
    return rows


def bool_count(rows: list[dict], key: str) -> int:
    return sum(bool(row[key]) for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default="scores_activation_patching.json")
    parser.add_argument("--task", default="task_discovery.json")
    parser.add_argument("--model-path", default="models/gemma-2-2b")
    parser.add_argument("--output-dir", default="analysis/activation_patching")
    parser.add_argument("--inspect-position", type=int, default=12)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    task = TaskSpec.from_json(args.task)
    scores = ComponentScores.from_json(args.scores)
    scores.ensure_valid(task)

    layers = sorted(task.layers)
    positions = sorted(task.token_positions)
    matrix = np.array(
        [[scores.component_scores[(layer, position)] for position in positions] for layer in layers],
        dtype=float,
    )

    layer_rows = [
        {
            "layer": layer,
            "mean_importance": float(matrix[index].mean()),
            "max_importance": float(matrix[index].max()),
            "max_token_position": positions[int(matrix[index].argmax())],
        }
        for index, layer in enumerate(layers)
    ]
    position_rows = [
        {
            "token_position": position,
            "mean_importance": float(matrix[:, index].mean()),
            "max_importance": float(matrix[:, index].max()),
            "max_layer": layers[int(matrix[:, index].argmax())],
        }
        for index, position in enumerate(positions)
    ]

    ranked = sorted(scores.component_scores.items(), key=lambda item: item[1], reverse=True)
    total_score = sum(value for _, value in ranked)
    running = 0.0
    coverage_rows: list[dict] = []
    for rank, ((layer, position), value) in enumerate(ranked, start=1):
        running += value
        coverage_rows.append(
            {
                "rank": rank,
                "layer": layer,
                "token_position": position,
                "score": value,
                "cumulative_score": running,
                "cumulative_coverage": running / total_score if total_score else 0.0,
            }
        )
    top20_rows = coverage_rows[:20]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    semantic_rows = inspect_position(task, tokenizer, args.inspect_position)
    clean_rows = [row for row in semantic_rows if row["variant"] == "clean"]
    corrupted_rows = [row for row in semantic_rows if row["variant"] == "corrupted"]
    unique_clean_tokens = sorted({row["decoded_token"] for row in clean_rows})
    unique_corrupted_tokens = sorted({row["decoded_token"] for row in corrupted_rows})

    write_csv(output_dir / "layer_summary.csv", layer_rows)
    write_csv(output_dir / "position_summary.csv", position_rows)
    write_csv(output_dir / "top20_units.csv", top20_rows)
    write_csv(output_dir / "cumulative_coverage.csv", coverage_rows)
    write_csv(output_dir / f"position_{args.inspect_position}_semantics.csv", semantic_rows)

    save_heatmap(matrix, layers, positions, output_dir / "heatmap.png")
    save_layer_summary(layer_rows, output_dir / "layer_summary.png")
    save_position_summary(position_rows, output_dir / "position_summary.png")
    save_top_units(top20_rows, output_dir / "top20_units.png")
    save_coverage(coverage_rows, output_dir / "cumulative_coverage.png")

    thresholds = {}
    cumulative = np.array([row["cumulative_coverage"] for row in coverage_rows])
    for threshold in (0.5, 0.8, 0.9, 0.95):
        thresholds[threshold] = int(np.searchsorted(cumulative, threshold) + 1)

    sample_rows = semantic_rows[:20]
    report_lines = [
        "# Activation Patching Analysis",
        "",
        f"- Units: {len(ranked)} ({len(layers)} layers × {len(positions)} token positions)",
        f"- Prompts: {len(task.prompts)}",
        f"- Score range: {ranked[-1][1]:.8f}–{ranked[0][1]:.8f}",
        f"- Top-10 cumulative coverage: {coverage_rows[9]['cumulative_coverage']:.2%}",
        f"- Top-20 cumulative coverage: {coverage_rows[19]['cumulative_coverage']:.2%}",
        "- Units needed for coverage: " + ", ".join(
            f"{int(level * 100)}%={count}" for level, count in thresholds.items()
        ),
        "",
        "## Top-20 units",
        "",
        "| Rank | Layer | Position | Score | Cumulative coverage |",
        "|---:|---:|---:|---:|---:|",
    ]
    report_lines.extend(
        f"| {row['rank']} | {row['layer']} | {row['token_position']} | {row['score']:.8f} | {row['cumulative_coverage']:.2%} |"
        for row in top20_rows
    )
    report_lines.extend(
        [
            "",
            f"## Position {args.inspect_position} semantics",
            "",
            f"Across {len(task.prompts)} prompt pairs ({len(semantic_rows)} clean/corrupted sequences):",
            f"- Last prompt token: {bool_count(semantic_rows, 'is_last_prompt_token')}/{len(semantic_rows)}",
            f"- Equals answer_position: {bool_count(semantic_rows, 'is_answer_position')}/{len(semantic_rows)}",
            f"- Padding token: {bool_count(semantic_rows, 'is_padding')}/{len(semantic_rows)}",
            f"- Punctuation/symbol token: {bool_count(semantic_rows, 'is_punctuation_or_symbol')}/{len(semantic_rows)}",
            f"- Unique clean decoded tokens: {len(unique_clean_tokens)} — {', '.join(unique_clean_tokens)}",
            f"- Unique corrupted decoded tokens: {len(unique_corrupted_tokens)} — {', '.join(unique_corrupted_tokens)}",
            "",
            "The model logits at `answer_position` predict the following answer token. Therefore, when position 12 equals both `answer_position` and the last prompt token, it represents the final context token used to predict the answer; it is not the answer token itself.",
            "",
            "### First 10 prompt pairs",
            "",
            "| Prompt | Variant | Length | Answer pos | Token piece | Decoded | Last | Padding | Punctuation |",
            "|---|---|---:|---:|---|---|---|---|---|",
        ]
    )
    report_lines.extend(
        f"| {row['prompt_id']} | {row['variant']} | {row['sequence_length']} | {row['answer_position']} | `{row['token_piece']}` | `{row['decoded_token']}` | {row['is_last_prompt_token']} | {row['is_padding']} | {row['is_punctuation_or_symbol']} |"
        for row in sample_rows
    )
    (output_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Wrote analysis to {output_dir}")
    print(f"Position {args.inspect_position}: last={bool_count(semantic_rows, 'is_last_prompt_token')}/{len(semantic_rows)}, answer_position={bool_count(semantic_rows, 'is_answer_position')}/{len(semantic_rows)}, padding={bool_count(semantic_rows, 'is_padding')}/{len(semantic_rows)}")


if __name__ == "__main__":
    main()

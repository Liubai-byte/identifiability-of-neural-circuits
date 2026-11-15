"""Activation patching over Gemma MLP outputs.

For every (layer, token_position) unit, this implementation runs the clean
prompt while replacing that unit's MLP output with the activation from the
paired corrupted prompt. The reported importance is the mean absolute change
in clean-prompt logit difference across all prompt pairs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from identifiability.contract import ComponentScores, DEFAULT_METRIC, PromptPair, TaskSpec
from identifiability.methods.base import CircuitMethod


class ActivationPatching(CircuitMethod):
    """Causal resample ablation at blocks.{layer}.hook_mlp_out."""

    name = "activation_patching"

    def __init__(
        self,
        model: Any | None = None,
        *,
        model_path: str | Path = "models/gemma-2-2b",
        device: str | None = None,
        dtype: str = "bfloat16",
        position_alignment: str = "absolute",
    ) -> None:
        if position_alignment not in {"absolute", "answer_relative"}:
            raise ValueError(
                "position_alignment must be 'absolute' or 'answer_relative'"
            )
        self.model = model
        self.model_path = Path(model_path)
        self.device = device
        self.dtype = dtype
        self.position_alignment = position_alignment

    def _load_model(self, task: TaskSpec) -> Any:
        if self.model is not None:
            return self.model
        if not self.model_path.is_dir():
            raise FileNotFoundError(
                f"本地模型目录不存在：{self.model_path}. "
                "请先下载 Gemma 2 2B，或通过 model_path 指定目录。"
            )

        import torch
        from transformer_lens import HookedTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        if not hasattr(torch, self.dtype):
            raise ValueError(f"不支持的 torch dtype：{self.dtype!r}")
        torch_dtype = getattr(torch, self.dtype)

        tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), local_files_only=True
        )
        hf_model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
        self.model = HookedTransformer.from_pretrained_no_processing(
            task.model_name,
            hf_model=hf_model,
            tokenizer=tokenizer,
            device=device,
            dtype=torch_dtype,
            default_prepend_bos=True,
        )
        self.model.eval()
        del hf_model
        return self.model

    @staticmethod
    def _hook_name(layer: int) -> str:
        return f"blocks.{layer}.hook_mlp_out"

    @staticmethod
    def _logit_diff(
        logits: Any,
        answer_position: int,
        answer_token_id: int,
        incorrect_token_id: int,
    ) -> float:
        value = (
            logits[0, answer_position, answer_token_id]
            - logits[0, answer_position, incorrect_token_id]
        )
        return float(value.detach().float().cpu().item())

    @staticmethod
    def _single_token_id(model: Any, text: str, prompt_id: str, field: str) -> int:
        tokens = model.to_tokens(text, prepend_bos=False)
        token_ids = tokens.reshape(-1).tolist()
        if len(token_ids) != 1:
            raise ValueError(
                f"prompt {prompt_id} 的 {field}={text!r} 必须恰好编码为一个 token，"
                f"实际得到 {len(token_ids)} 个：{token_ids}"
            )
        return int(token_ids[0])

    @staticmethod
    def _validate_task(task: TaskSpec, model: Any) -> None:
        errors = task.validate()
        if errors:
            raise ValueError("TaskSpec 校验失败：\n  - " + "\n  - ".join(errors))
        if task.metric != DEFAULT_METRIC:
            raise ValueError(
                f"activation patching 只支持 metric={DEFAULT_METRIC!r}，"
                f"收到 {task.metric!r}"
            )
        n_layers = int(model.cfg.n_layers)
        invalid_layers = sorted({layer for layer in task.layers if not 0 <= layer < n_layers})
        if invalid_layers:
            raise ValueError(
                f"层编号越界：{invalid_layers}；模型共有 {n_layers} 层（0..{n_layers - 1}）"
            )
        invalid_positions = sorted({pos for pos in task.token_positions if pos < 0})
        if invalid_positions:
            raise ValueError(f"token_position 必须 >= 0，收到 {invalid_positions}")

    def _score_prompt(
        self,
        model: Any,
        prompt: PromptPair,
        layers: list[int],
        token_positions: list[int],
    ) -> dict[tuple[int, int], float]:
        import torch

        clean_tokens = model.to_tokens(prompt.clean, prepend_bos=True)
        corrupted_tokens = model.to_tokens(prompt.corrupted, prepend_bos=True)
        if clean_tokens.shape != corrupted_tokens.shape:
            raise ValueError(
                f"prompt {prompt.id} 的 clean/corrupted token 长度必须一致，"
                f"收到 {clean_tokens.shape[-1]} 和 {corrupted_tokens.shape[-1]}"
            )

        sequence_length = int(clean_tokens.shape[-1])
        if self.position_alignment == "answer_relative":
            answer_position = sequence_length - 1
            max_logical_position = max(token_positions)
            actual_positions = {
                logical_position: answer_position
                - (max_logical_position - logical_position)
                for logical_position in token_positions
            }
        else:
            answer_position = prompt.answer_position
            actual_positions = {position: position for position in token_positions}

        required_positions = set(actual_positions.values()) | {answer_position}
        out_of_range = sorted(
            pos for pos in required_positions if pos < 0 or pos >= sequence_length
        )
        if out_of_range:
            raise ValueError(
                f"prompt {prompt.id} 的 token 位置越界：{out_of_range}；"
                f"序列长度为 {sequence_length}（含 BOS）"
            )

        answer_id = self._single_token_id(
            model, prompt.answer_token, prompt.id, "answer_token"
        )
        incorrect_id = self._single_token_id(
            model,
            prompt.incorrect_answer_token,
            prompt.id,
            "incorrect_answer_token",
        )

        hook_names = {self._hook_name(layer) for layer in layers}
        names_filter = lambda name: name in hook_names
        with torch.inference_mode():
            clean_logits = model(clean_tokens, return_type="logits")
            clean_logit_diff = self._logit_diff(
                clean_logits, answer_position, answer_id, incorrect_id
            )
            _, corrupted_cache = model.run_with_cache(
                corrupted_tokens,
                names_filter=names_filter,
                return_type=None,
            )

            scores: dict[tuple[int, int], float] = {}
            for layer in layers:
                hook_name = self._hook_name(layer)
                corrupted_mlp_out = corrupted_cache[hook_name]
                for token_position in token_positions:
                    def patch_mlp_out(
                        activation: Any,
                        hook: Any,
                        *,
                        source: Any = corrupted_mlp_out,
                        position: int = actual_positions[token_position],
                    ) -> Any:
                        patched = activation.clone()
                        patched[:, position, :] = source[:, position, :]
                        return patched

                    patched_logits = model.run_with_hooks(
                        clean_tokens,
                        return_type="logits",
                        fwd_hooks=[(hook_name, patch_mlp_out)],
                    )
                    patched_logit_diff = self._logit_diff(
                        patched_logits,
                        answer_position,
                        answer_id,
                        incorrect_id,
                    )
                    scores[(layer, token_position)] = abs(
                        clean_logit_diff - patched_logit_diff
                    )
        return scores

    def score(self, task: TaskSpec) -> ComponentScores:
        model = self._load_model(task)
        self._validate_task(task, model)

        totals = {
            (layer, token_position): 0.0
            for layer in task.layers
            for token_position in task.token_positions
        }
        for prompt in task.prompts:
            prompt_scores = self._score_prompt(
                model, prompt, task.layers, task.token_positions
            )
            for unit, value in prompt_scores.items():
                totals[unit] += value

        prompt_count = len(task.prompts)
        scores = {unit: total / prompt_count for unit, total in totals.items()}
        result = ComponentScores(
            method=self.name,
            task=task.task,
            model_name=task.model_name,
            component_scores=scores,
            method_params={
                "patching_type": "resample_ablation",
                "patch_direction": "clean_mlp_out<-corrupted_mlp_out",
                "hook": "blocks.{layer}.hook_mlp_out",
                "aggregation": "mean_absolute_logit_diff_change",
                "prepend_bos": True,
                "position_alignment": self.position_alignment,
                "dtype": self.dtype,
                "model_path": str(self.model_path),
            },
        )
        result.ensure_valid(task)
        return result

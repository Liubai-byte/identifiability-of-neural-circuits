"""方法三：内部积分梯度（EAP-IG @ node 级），实现者 C。

在 (MLP 层, token 位置) 这个 node 粒度上，对内部 MLP 输出做积分梯度，
把归因幅度（取绝对值）作为重要性分数。

算法（对每条 prompt）：
1. 前向 clean / corrupted，缓存每层 MLP 输出 h_clean、h_base（基线）；
2. 沿路径 h_α = h_base + α·(h_clean - h_base) 取 m 个 α 点，把每层 MLP 输出
   替换成 h_α，前向算 logit_diff、反向累加梯度 ∇_h；
3. 归因 = Σ_hidden( (h_clean - h_base) ⊙ mean_α ∇_h logit_diff )，
   即每个 (layer, token_position) 得到一个标量贡献，跨 prompt 平均后取绝对值上报。
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from identifiability.contract import ComponentScores, PromptPair, TaskSpec
from identifiability.methods.base import CircuitMethod
from identifiability.model.loader import load_model_by_name


class IntegratedGradients(CircuitMethod):
    name = "integrated_gradients"

    def __init__(
        self,
        n_steps: int = 30,
        baseline: str = "corrupted",
        device: str | None = None,
        dtype: str | None = "bfloat16",
        position_alignment: str = "answer_relative",
        model_path: str | None = None,
        model=None,
        tokenizer=None,
    ) -> None:
        if n_steps < 2:
            raise ValueError("n_steps 必须 >= 2")
        if baseline not in {"corrupted", "zero"}:
            raise ValueError("baseline 必须是 'corrupted' 或 'zero'")
        if position_alignment not in {"absolute", "answer_relative"}:
            raise ValueError(
                "position_alignment 必须是 'absolute' 或 'answer_relative'"
            )
        #: 积分路径的离散点数量，越大越精确、越慢
        self.n_steps = n_steps
        #: 积分基线："corrupted"（污染 prompt 的激活）或 "zero"（零向量）
        self.baseline = baseline
        #: 计算设备；None 时由 loader 自动选择
        self.device = device
        #: 加载模型用的 dtype（实际精度由已加载模型决定，此处仅作记录）
        self.dtype = dtype
        #: token 位置对齐方式；与 B（激活修补）约定一致，统一用 "answer_relative"
        #: （把 task.json 的逻辑位置 0..12 右对齐到真实末位 "to" token）
        self.position_alignment = position_alignment
        #: 本地模型目录；传了则离线加载（云端免下 HF），否则按 model_name 下载
        self.model_path = model_path
        #: 供测试注入已加载的模型/分词器，避免重复加载
        self._model = model
        self._tokenizer = tokenizer
        self._runtime_device: str | None = None

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #
    def score(self, task: TaskSpec) -> ComponentScores:
        """对 task 里所有 prompt 跑 EAP-IG，聚合出 (layer, token) 重要性分数。"""
        prompt_attributions = {
            prompt.id: self.attribution_for_prompt(task, prompt)
            for prompt in task.prompts
        }
        return self.aggregate_prompt_attributions(task, prompt_attributions)

    def attribution_for_prompt(
        self,
        task: TaskSpec,
        prompt: PromptPair,
    ) -> dict[tuple[int, int], float]:
        """计算单条 prompt 的带符号 node-level IG。

        这个公开接口供长时间实验逐条保存结果和断点续跑。返回值保持带符号；
        正式 ``ComponentScores`` 仍由 :meth:`aggregate_prompt_attributions`
        按原口径执行“跨 prompt 平均后取绝对值”。
        """
        model, tokenizer, device, mlp_modules = self._runtime(task)
        return self._attribution_for_prompt(
            model,
            tokenizer,
            mlp_modules,
            prompt,
            device,
            task.token_positions,
        )

    def aggregate_prompt_attributions(
        self,
        task: TaskSpec,
        prompt_attributions: Mapping[
            str, Mapping[tuple[int, int], float]
        ],
        *,
        extra_method_params: Mapping[str, object] | None = None,
    ) -> ComponentScores:
        """把逐样本带符号归因聚合成契约规定的非负正式分数。"""
        if not prompt_attributions:
            raise ValueError("prompt_attributions 为空")

        expected_ids = {prompt.id for prompt in task.prompts}
        unknown_ids = sorted(set(prompt_attributions) - expected_ids)
        if unknown_ids:
            raise ValueError(f"存在 task 之外的 prompt id：{unknown_ids[:5]}")

        accum: dict[tuple[int, int], float] = {}
        for attr in prompt_attributions.values():
            for key, value in attr.items():
                accum[key] = accum.get(key, 0.0) + float(value)

        n = len(prompt_attributions)
        scores = {
            (layer, pos): float(abs(accum.get((layer, pos), 0.0) / n))
            for layer in task.layers
            for pos in task.token_positions
        }
        params: dict[str, object] = {
            "baseline": self.baseline,
            "n_steps": self.n_steps,
            "dtype": self.dtype,
            "device": self._runtime_device or self.device,
            "position_alignment": self.position_alignment,
            "prepend_bos": True,
            "aggregation": "abs(mean_signed_attribution_over_prompts)",
            "num_prompts": n,
        }
        if extra_method_params:
            params.update(extra_method_params)

        result = ComponentScores(
            method=self.name,
            task=task.task,
            model_name=task.model_name,
            component_scores=scores,
            method_params=params,
        )
        result.ensure_valid(task)
        return result

    def _runtime(self, task: TaskSpec):
        """惰性加载并缓存模型运行时，避免逐 prompt 重复初始化。"""
        if self._model is None or self._tokenizer is None:
            self._model, self._tokenizer = load_model_by_name(
                task.model_name,
                device=self.device,
                dtype=self.dtype or "bfloat16",
                model_path=self.model_path,
            )
        model, tokenizer = self._model, self._tokenizer

        # 设备优先取显式参数，否则从已加载模型反推（如注入的测试模型）
        device = self.device or str(next(model.parameters()).device)
        self._runtime_device = device
        mlp_modules = self._find_mlp_layers(model)
        invalid_layers = sorted(set(task.layers) - set(range(len(mlp_modules))))
        if invalid_layers:
            raise ValueError(f"task 层编号超出模型范围：{invalid_layers}")
        return model, tokenizer, device, mlp_modules

    # ------------------------------------------------------------------ #
    # 单条 prompt 的 node 级积分梯度
    # ------------------------------------------------------------------ #
    def _attribution_for_prompt(
        self,
        model,
        tokenizer,
        mlp_modules: list,
        prompt,
        device: str,
        token_positions: list[int],
    ) -> dict[tuple[int, int], float]:
        """返回单条 prompt 的 (layer, token_position) → 归因标量。"""
        clean_ids = self._token_ids(tokenizer, prompt.clean, device)
        corr_ids = self._token_ids(tokenizer, prompt.corrupted, device)

        if clean_ids.shape != corr_ids.shape:
            raise ValueError(
                f"prompt {prompt.id} 的 clean/corrupted token 长度不同："
                f"{clean_ids.shape[1]} != {corr_ids.shape[1]}"
            )
        seq = clean_ids.shape[1]

        # token 位置对齐（与 B 的 activation_patching 约定一致）：
        # - answer_relative：真实答案位置 = 末位 token（"to"），逻辑位置 0..12 右对齐到它；
        # - absolute：直接用 task.json 的 answer_position / 位置索引。
        if self.position_alignment == "answer_relative":
            answer_position = seq - 1
            max_logical = max(token_positions)
            actual_positions = {
                lp: answer_position - (max_logical - lp) for lp in token_positions
            }
        else:
            answer_position = prompt.answer_position
            actual_positions = {lp: lp for lp in token_positions}

        out_of_range = sorted(
            real_pos
            for real_pos in set(actual_positions.values()) | {answer_position}
            if real_pos < 0 or real_pos >= seq
        )
        if out_of_range:
            raise ValueError(
                f"prompt {prompt.id} 的 token 位置越界：{out_of_range}；序列长度={seq}"
            )

        h_clean = self._cache_mlp_outputs(model, clean_ids, mlp_modules)
        if self.baseline == "corrupted":
            h_base = self._cache_mlp_outputs(model, corr_ids, mlp_modules)
        else:  # zero 基线
            h_base = [torch.zeros_like(h) for h in h_clean]

        n_layer = len(mlp_modules)
        # EAP 的 Δ：clean 与基线之差，形状 [1, seq, hidden]
        delta = [h_clean[i] - h_base[i] for i in range(n_layer)]

        ans_id = self._single_token_id(tokenizer, prompt.answer_token)
        inc_id = self._single_token_id(tokenizer, prompt.incorrect_answer_token)

        grad_acc = [torch.zeros_like(d) for d in delta]
        for alpha in torch.linspace(0.0, 1.0, self.n_steps, device=device):
            # 插值后的每层 MLP 输出，作为下游计算的"输入"并保留梯度
            interp = [
                (h_base[i] + alpha * delta[i]).clone().detach().requires_grad_(True)
                for i in range(n_layer)
            ]
            logits = self._forward_with_replacement(
                model, clean_ids, mlp_modules, interp
            )
            logit_diff = (
                logits[0, answer_position, ans_id] - logits[0, answer_position, inc_id]
            )
            grads = torch.autograd.grad(
                logit_diff,
                interp,
                allow_unused=True,
            )
            for i, grad in enumerate(grads):
                if grad is not None:
                    grad_acc[i] = grad_acc[i] + grad.detach()

        # 归因 = Σ_hidden( Δ ⊙ mean_α ∇_h )，按逻辑 token 位置映射到真实位置
        attr: dict[tuple[int, int], float] = {}
        for l in range(n_layer):
            contrib = (delta[l] * (grad_acc[l] / self.n_steps)).sum(dim=-1)  # [1, seq]
            for logical_pos, real_pos in actual_positions.items():
                if 0 <= real_pos < seq:
                    attr[(l, logical_pos)] = float(contrib[0, real_pos].item())
        return attr

    # ------------------------------------------------------------------ #
    # 工具函数
    # ------------------------------------------------------------------ #
    @staticmethod
    def _find_mlp_layers(model) -> list:
        """按层序找出所有 MLP 子模块（Gemma2 → Gemma2MLP，GPT-2 → GPT2MLP）。"""
        mlps = [m for _, m in model.named_modules() if type(m).__name__.endswith("MLP")]
        if not mlps:
            raise RuntimeError("未在模型中找到任何 MLP 模块，无法做 node 级归因")
        return mlps

    @staticmethod
    def _token_ids(tokenizer, text: str, device: str) -> torch.Tensor:
        """tokenize 整句，返回 [1, seq] 的 input_ids。

        保持 tokenizer 默认的 add_special_tokens（含 BOS），与 D 用 HF tokenizer
        生成 answer_position / token_positions 的约定保持一致。
        """
        return tokenizer(text, return_tensors="pt").input_ids.to(device)

    @staticmethod
    def _single_token_id(tokenizer, text: str) -> int:
        """把单个 token 文本（如 " Mary"）转成 token id。"""
        ids = tokenizer(text, add_special_tokens=False).input_ids
        if len(ids) != 1:
            raise ValueError(f"{text!r} 必须编码为单个 token，实际得到 {ids}")
        return int(ids[0])

    @staticmethod
    def _cache_mlp_outputs(model, input_ids, mlp_modules: list) -> list[torch.Tensor]:
        """前向一次，缓存每层 MLP 输出（detach，供作真值/基线）。"""
        cache: list = [None] * len(mlp_modules)
        handles = []
        for i, mod in enumerate(mlp_modules):

            def _hook(module, args, output, _i=i):
                cache[_i] = output.detach()

            handles.append(mod.register_forward_hook(_hook))
        try:
            with torch.no_grad():
                model(input_ids=input_ids)
        finally:
            for h in handles:
                h.remove()
        return cache

    @staticmethod
    def _forward_with_replacement(model, input_ids, mlp_modules: list, replacements):
        """前向时把每层 MLP 输出替换成 replacements[i]，返回 logits。"""
        handles = []
        for mod, rep in zip(mlp_modules, replacements):

            def _hook(module, args, output, _rep=rep):
                return _rep

            handles.append(mod.register_forward_hook(_hook))
        try:
            logits = model(input_ids=input_ids).logits
        finally:
            for h in handles:
                h.remove()
        return logits

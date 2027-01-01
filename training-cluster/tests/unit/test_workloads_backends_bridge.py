"""Unit tests for workloads (SFT/DPO/GRPO), sandboxed rewards, pluggable TrainerBackends,
streaming BF16/GGUF/Ollama export, Oflo bridge (10-pattern redaction + MonitorModels.cs),
:29520 HTTP/SSE telemetry server, and oflo-train CLI.
"""
from __future__ import annotations

import copy
import io
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import torch
from peft import LoraConfig, get_peft_model, inject_adapter_in_model
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

from oflo_train.cli import GracefulShutdownController, build_parser, main as cli_main
from oflo_train.engine.rewards import (
    PluginSpec,
    RewardVerifier,
    score_code_pytest,
    score_json_schema,
    score_math_exact,
    score_regex_format,
    validate_code_ast,
)
from oflo_train.engine.workloads import (
    DPOWorkload,
    DPOWorkloadConfig,
    GRPOWorkload,
    GRPOWorkloadConfig,
    RefCacheKey,
    RefLogProbCache,
    SFTWorkload,
    build_eos_completion_mask,
    compute_dpo_loss,
    compute_group_advantages,
    compute_grpo_loss,
    compute_sequence_logprobs,
    disable_adapters_context,
    schulman_k3_kl,
)
from oflo_train.export import (
    LlamaRouterExportError,
    assert_not_llama_router,
    build_ollama_modelfile,
    canonicalize_peft_key,
    compute_lora_scale,
    convert_hf_to_gguf,
    gather_peft_state_dict,
    register_ollama_model,
    save_canonical_peft_adapter,
    streaming_merge_bf16,
    verify_peft_reload,
)
from oflo_train.oflo_bridge import (
    MONITOR_TRAINING_STATUS_KEYS,
    REDACTION_PATTERNS,
    InboxCursorReader,
    OfloStatusBridge,
    RunLockError,
    RunLockManager,
    redact_secrets,
)
from oflo_train.schemas import NodeTelemetry, TelemetrySnapshot
from oflo_train.security import generate_cluster_token, write_token_env_file
from oflo_train.telemetry import TelemetryHub, TelemetryServer
from oflo_train.trainer_backends import (
    AxolotlBackend,
    BackendUnsupportedError,
    LlamaFactoryBackend,
    NativeTrainerBackend,
    TorchTuneBackend,
    TrainerRoundConfig,
    TrlTrainerBackend,
    UnslothTrainerBackend,
    extract_peft_state_dict,
    get_trainer_backend,
    list_trainer_backends,
    sync_external_cli_diloco_round,
)


# ---------------------------------------------------------------------------
# Helpers & Top-Level Picklable Custom Reward Hooks (Windows spawn safe)
# ---------------------------------------------------------------------------


def _custom_hook_fast_or_hang(completion: str, metadata: Dict[str, Any]) -> float:
    if "HANG_FOREVER" in completion:
        while True:
            time.sleep(0.05)
    return 1.0 if metadata.get("needle", "") in completion else 0.0


def _make_tiny_llama(seed: int = 42) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


class _DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        vals = [i for i in ids if not (skip_special_tokens and i in (0, 1, 2))]
        # Deterministic decode mapping so tests can verify math_exact / regex_format
        return f"\\boxed{{{sum(vals) % 10}}}"


def _mutate_lora_weights_nonzero(model: torch.nn.Module) -> None:
    """Perturb lora_B away from zero so adapter-enabled != adapter-disabled outputs."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.fill_(0.25)
            elif "lora_A" in name:
                p.fill_(0.15)


# ---------------------------------------------------------------------------
# 1. DPO Parity (Zero-VRAM disable_adapters) + SQLite Ref Cache Key Tests
# ---------------------------------------------------------------------------


def test_dpo_disable_adapters_parity_peft_and_injected() -> None:
    """Zero-VRAM disable_adapters() must match an independent frozen base copy (atol=1e-6)
    for BOTH PeftModel and inject_adapter_in_model models.
    """
    base_ref = _make_tiny_llama(seed=101)
    base_for_peft = copy.deepcopy(base_ref)
    base_for_inject = copy.deepcopy(base_ref)

    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        use_rslora=True,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_for_peft, lora_cfg)
    _mutate_lora_weights_nonzero(peft_model)

    injected_model = inject_adapter_in_model(lora_cfg, base_for_inject)
    _mutate_lora_weights_nonzero(injected_model)

    torch.manual_seed(7)
    input_ids = torch.randint(3, 60, (2, 10))
    attn_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :4] = -100

    # Independent base model logprobs
    ref_lp, _ = compute_sequence_logprobs(base_ref, input_ids, attn_mask, labels, disable_adapters=False)
    # Active LoRA logprobs must differ from base once lora_B != 0
    active_lp, _ = compute_sequence_logprobs(peft_model, input_ids, attn_mask, labels, disable_adapters=False)
    assert not torch.allclose(active_lp, ref_lp, atol=1e-4)

    # Zero-VRAM disable_adapters() must match independent base exactly
    peft_disabled_lp, _ = compute_sequence_logprobs(peft_model, input_ids, attn_mask, labels, disable_adapters=True)
    inj_disabled_lp, _ = compute_sequence_logprobs(injected_model, input_ids, attn_mask, labels, disable_adapters=True)

    assert torch.allclose(peft_disabled_lp, ref_lp, atol=1e-6)
    assert torch.allclose(inj_disabled_lp, ref_lp, atol=1e-6)


def test_dpo_paired_batch_parity_and_sqlite_cache_key_invalidation(tmp_path: Path) -> None:
    """Verify paired [chosen; rejected] parity, DPO step updates, and strict 3-digest SQLite cache keys."""
    base = _make_tiny_llama(seed=17)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, use_rslora=True, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base, lora_cfg)
    _mutate_lora_weights_nonzero(model)

    torch.manual_seed(9)
    chosen_ids = torch.randint(3, 60, (2, 10))
    chosen_mask = torch.ones_like(chosen_ids)
    chosen_labels = chosen_ids.clone()
    chosen_labels[:, :3] = -100

    rejected_ids = torch.randint(3, 60, (2, 8))
    rejected_mask = torch.ones_like(rejected_ids)
    rejected_labels = rejected_ids.clone()
    rejected_labels[:, :3] = -100

    batch = {
        "chosen_input_ids": chosen_ids,
        "chosen_attention_mask": chosen_mask,
        "chosen_labels": chosen_labels,
        "rejected_input_ids": rejected_ids,
        "rejected_attention_mask": rejected_mask,
        "rejected_labels": rejected_labels,
    }

    cache_db = tmp_path / "dpo_ref.sqlite"
    key_v1 = RefCacheKey(
        weights_manifest_sha256="w" * 64,
        tokenizer_sha256="t" * 64,
        chat_template_sha256="c" * 64,
    )

    with RefLogProbCache(cache_db) as cache:
        dpo = DPOWorkload(DPOWorkloadConfig(beta=0.1, pad_token_id=0), ref_cache=cache, cache_key=key_v1)

        # Paired pass matches independent chosen/rejected forward passes
        pc, pr, _, _ = dpo.compute_paired_logprobs(model, batch, disable_adapters=False)
        sep_c, _ = compute_sequence_logprobs(model, chosen_ids, chosen_mask, chosen_labels)
        sep_r, _ = compute_sequence_logprobs(model, rejected_ids, rejected_mask, rejected_labels)
        assert torch.allclose(pc, sep_c, atol=1e-5)
        assert torch.allclose(pr, sep_r, atol=1e-5)

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        res1 = dpo.step_solo(model, batch, opt)
        assert res1.workload == "dpo"
        assert res1.workload_metrics["ref_cache_misses"] == 2.0
        assert res1.workload_metrics["ref_cache_hits"] == 0.0
        assert cache.count() == 2

        # Second step with identical 3-digest key hits cache 100%
        res2 = dpo.step_solo(model, batch, opt)
        assert res2.workload_metrics["ref_cache_hits"] == 2.0
        assert res2.workload_metrics["ref_cache_misses"] == 0.0

        # Mutating ANY of the 3 digests must strictly invalidate cache
        for bad_key in (
            RefCacheKey("x" * 64, key_v1.tokenizer_sha256, key_v1.chat_template_sha256),
            RefCacheKey(key_v1.weights_manifest_sha256, "y" * 64, key_v1.chat_template_sha256),
            RefCacheKey(key_v1.weights_manifest_sha256, key_v1.tokenizer_sha256, "z" * 64),
        ):
            dpo_bad = DPOWorkload(DPOWorkloadConfig(beta=0.1), ref_cache=cache, cache_key=bad_key)
            _rc, _rr, hits, misses = dpo_bad.get_reference_logprobs(model, batch)
            assert hits == 0 and misses == 2


# ---------------------------------------------------------------------------
# 2. GRPO Advantage, Schulman k3 KL, EOS Early-Stop Masking & Sandboxed Rewards
# ---------------------------------------------------------------------------


def test_grpo_advantage_schulman_k3_kl_and_eos_masking() -> None:
    # Group advantage normalization including zero-variance degenerate group
    rewards = torch.tensor([0.0, 1.0, 1.0, 2.0, 0.5, 0.5, 0.5, 0.5])
    adv = compute_group_advantages(rewards, group_size=4)
    assert torch.isfinite(adv).all()
    assert abs(float(adv[:4].mean().item())) < 1e-5
    assert abs(float(adv[:4].std(unbiased=False).item()) - 1.0) < 1e-4
    assert torch.allclose(adv[4:], torch.zeros(4), atol=1e-6)

    # Schulman k3 KL properties: 0 at identity, strictly >= 0 everywhere, matches exp(r)-r-1
    pol = torch.tensor([[-1.2, -0.5, -2.0], [-0.1, -3.0, -0.7]])
    ref = torch.tensor([[-1.2, -0.8, -1.5], [-0.4, -2.1, -0.7]])
    kl_zero = schulman_k3_kl(pol, pol)
    assert torch.allclose(kl_zero, torch.zeros_like(pol), atol=1e-6)
    kl = schulman_k3_kl(pol, ref)
    assert bool((kl >= 0.0).all())
    r = ref - pol
    expected = torch.exp(r) - r - 1.0
    assert torch.allclose(kl, expected, atol=1e-5)

    # EOS masking zeroes out all tokens strictly after first EOS -> zero gradient post-EOS
    comp_ids = torch.tensor(
        [
            [5, 8, 2, 19, 21],  # EOS at idx 2 -> mask [1, 1, 1, 0, 0]
            [7, 2, 2, 11, 12],  # EOS at idx 1 -> mask [1, 1, 0, 0, 0]
        ]
    )
    mask = build_eos_completion_mask(comp_ids, eos_token_id=2, include_eos=True)
    expected_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0]])
    assert torch.equal(mask, expected_mask)

    pol_lps = torch.full((2, 5), -1.0, requires_grad=True)
    old_lps = torch.full((2, 5), -1.1)
    ref_lps = torch.full((2, 5), -0.9)
    loss, m = compute_grpo_loss(pol_lps, old_lps, ref_lps, torch.tensor([1.0, -1.0]), mask, kl_beta=0.04)
    loss.backward()
    assert pol_lps.grad is not None
    # Post-EOS positions MUST have exact zero gradient
    assert torch.equal(pol_lps.grad[0, 3:], torch.zeros(2))
    assert torch.equal(pol_lps.grad[1, 2:], torch.zeros(3))
    assert m["grpo_kl_divergence"] >= 0.0


def test_grpo_dynamic_cache_eos_early_stop_and_solo_step() -> None:
    """Verify microbatched DynamicCache decode stops early on EOS and executes full GRPO step."""
    base = _make_tiny_llama(seed=23)
    # Bias lm_head so EOS (token 2) is strongly favored under greedy decode -> guaranteed early stop
    with torch.no_grad():
        base.lm_head.weight.zero_()
        base.lm_head.weight[2].fill_(5.0)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base, lora_cfg)

    grpo_early = GRPOWorkload(
        GRPOWorkloadConfig(
            group_size=2,
            max_new_tokens=12,
            decode_microbatch_size=2,
            temperature=0.0,  # greedy -> immediately hits EOS
            eos_token_id=2,
            pad_token_id=0,
        ),
        reward_verifier=RewardVerifier([PluginSpec("math_exact")]),
    )
    prompt_ids = torch.tensor([[1, 5, 6, 7]])
    rollout = grpo_early.generate_group_completions(model, prompt_ids, eos_token_id=2, pad_token_id=0)
    assert rollout.stopped_early is True
    assert rollout.steps_decoded == 1
    assert rollout.completion_ids.shape == (2, 1)

    # Full GRPO step with sampling + verifiable reward
    base2 = _make_tiny_llama(seed=29)
    model2 = get_peft_model(base2, lora_cfg)
    grpo = GRPOWorkload(
        GRPOWorkloadConfig(
            group_size=2,
            max_new_tokens=4,
            decode_microbatch_size=2,
            temperature=1.0,
            eos_token_id=2,
            pad_token_id=0,
        ),
        reward_verifier=RewardVerifier([PluginSpec("regex_format", config={"pattern": r"\\boxed\{\d+\}"})]),
    )
    opt = torch.optim.AdamW([p for p in model2.parameters() if p.requires_grad], lr=1e-3)
    step_res = grpo.step_solo(model2, prompt_ids, None, _DummyTokenizer(), [{}], opt)
    assert step_res.workload == "grpo"
    assert torch.isfinite(torch.tensor(step_res.loss))
    assert step_res.workload_metrics["grpo_mean_reward"] == pytest.approx(1.0)
    assert step_res.workload_metrics["grpo_kl_divergence"] >= 0.0


def test_sandboxed_rewards_plugins_and_timeout_isolation() -> None:
    # AST gate blocks dangerous imports & builtins
    ok_bad, reason_bad = validate_code_ast("import os\nos.system('echo hi')")
    assert not ok_bad and "blocked_import" in reason_bad

    # Direct unit verification of math_exact, json_schema, regex_format, code_pytest
    assert score_math_exact(r"Therefore \boxed{\frac{3}{6}}", {"expected_answer": "0.5"}, {})[0] == 1.0
    assert score_math_exact("#### 42", {"expected_answer": "42"}, {})[0] == 1.0
    assert score_math_exact("#### 41", {"expected_answer": "42"}, {})[0] == 0.0

    schema = {
        "type": "object",
        "required": ["name", "count"],
        "properties": {"name": {"type": "string"}, "count": {"type": "integer", "minimum": 1}},
        "additionalProperties": False,
    }
    assert score_json_schema('```json\n{"name": "ok", "count": 3}\n```', {"json_schema": schema}, {})[0] == 1.0
    assert score_json_schema('{"name": "ok", "count": 0}', {"json_schema": schema}, {})[0] == 0.0
    assert score_json_schema('{"name": "ok", "count": 2, "extra": 1}', {"json_schema": schema}, {})[0] == 0.0

    assert score_regex_format(
        "<think>step 1</think>\nANSWER: 7",
        {"pattern": r"ANSWER:\s*7"},
        {"require_think_tags": True},
    )[0] == 1.0

    # code_pytest: passing vs failing vs infinite-loop timeout isolation via ProcessPoolExecutor
    verifier_code = RewardVerifier([PluginSpec("code_pytest", timeout_sec=1.2)], max_workers=2)
    t0 = time.monotonic()
    code_res = verifier_code.evaluate(
        [
            "def add(a, b):\n    return a + b",
            "def add(a, b):\n    while True:\n        pass",
        ],
        [
            {"tests": "def test_add():\n    assert add(2, 3) == 5"},
            {"tests": "def test_add():\n    assert add(2, 3) == 5"},
        ],
    )
    elapsed = time.monotonic() - t0
    assert code_res.scores[0] == pytest.approx(1.0)
    assert code_res.scores[1] == pytest.approx(0.0)
    assert 1 in code_res.timed_out_indices
    assert elapsed < 30.0  # bounded well below hang

    # Custom hook inside ProcessPoolExecutor with strict wall-clock timeout isolation
    verifier_custom = RewardVerifier(
        [PluginSpec("custom", timeout_sec=1.0, custom_hook=_custom_hook_fast_or_hang)],
        max_workers=2,
    )
    t1 = time.monotonic()
    custom_res = verifier_custom.evaluate(
        ["valid result PASS_TOKEN", "HANG_FOREVER"],
        [{"needle": "PASS_TOKEN"}, {"needle": "PASS_TOKEN"}],
    )
    elapsed_custom = time.monotonic() - t1
    assert custom_res.scores[0] == pytest.approx(1.0)
    assert custom_res.scores[1] == pytest.approx(0.0)
    assert 1 in custom_res.timed_out_indices
    assert elapsed_custom < 30.0


# ---------------------------------------------------------------------------
# 3. Pluggable TrainerBackend Adapters (Native, TRL, Unsloth, LLaMA-Factory/Axolotl/TorchTune)
# ---------------------------------------------------------------------------


def test_trainer_backends_registry_gates_and_external_cli_diloco_sync(tmp_path: Path) -> None:
    names = {b["name"] for b in list_trainer_backends()}
    assert names == {"native", "trl", "unsloth", "llama_factory", "axolotl", "torchtune"}

    # Native supports every topology & device, and runs a real SFT round with non-zero PEFT deltas
    native = get_trainer_backend("native")
    assert isinstance(native, NativeTrainerBackend)
    native.validate_plan("grpo", "pipeline_1f1b", "mps")

    model = get_peft_model(
        _make_tiny_llama(seed=5),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    ids = torch.randint(3, 60, (2, 8))
    sft_batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
    n_res = native.run_round(
        TrainerRoundConfig(
            model_id_or_path="tiny",
            dataset_path="mem",
            output_dir=tmp_path / "native",
            workload="sft",
            parallelism_mode="solo",
            device_backend="cpu",
            steps=2,
            learning_rate=1e-2,
        ),
        model=model,
        batches=[sft_batch, sft_batch],
    )
    assert n_res.steps_completed == 2
    assert n_res.delta_state_dict and any(v.abs().sum().item() > 0 for v in n_res.delta_state_dict.values())

    # TRL rejects pipeline_1f1b loudly, accepts solo & weighted_diloco
    trl_be = get_trainer_backend("trl")
    assert isinstance(trl_be, TrlTrainerBackend)
    with pytest.raises(BackendUnsupportedError):
        trl_be.validate_plan("sft", "pipeline_1f1b", "cuda")
    trl_be.validate_plan("dpo", "weighted_diloco", "cpu")

    class _FakeTrlTrainer:
        def __init__(self, m: torch.nn.Module) -> None:
            self.m = m

        def train(self) -> Any:
            with torch.no_grad():
                for n, p in self.m.named_parameters():
                    if "lora_B" in n:
                        p.add_(0.1)
            return type("Out", (), {"training_loss": 0.75, "global_step": 3})()

    pytest.importorskip("trl")
    trl_res = trl_be.run_round(
        TrainerRoundConfig(
            model_id_or_path="tiny",
            dataset_path="mem",
            output_dir=tmp_path / "trl",
            workload="sft",
            parallelism_mode="weighted_diloco",
            device_backend="cpu",
            steps=3,
            extra={"trl_trainer_factory": lambda model, tokenizer, config: _FakeTrlTrainer(model)},
        ),
        model=model,
    )
    assert trl_res.steps_completed == 3
    assert trl_res.loss == pytest.approx(0.75)
    assert trl_res.delta_state_dict and any(
        torch.allclose(v, torch.full_like(v, 0.1), atol=1e-5)
        for k, v in trl_res.delta_state_dict.items()
        if "lora_B" in k
    )

    # Unsloth strictly capability-gated to CUDA/ROCm and solo/weighted_diloco
    unsloth_be = get_trainer_backend("unsloth")
    assert isinstance(unsloth_be, UnslothTrainerBackend)
    for bad_dev in ("cpu", "mps", "xpu"):
        with pytest.raises(BackendUnsupportedError):
            unsloth_be.validate_plan("sft", "solo", bad_dev)  # type: ignore[arg-type]
    with pytest.raises(BackendUnsupportedError):
        unsloth_be.validate_plan("sft", "pipeline_1f1b", "cuda")
    unsloth_be.validate_plan("grpo", "weighted_diloco", "cuda")
    unsloth_be.validate_plan("sft", "weighted_diloco", "rocm")

    # External CLI backends (LLaMA-Factory, Axolotl, TorchTune): YAML + CLI + WeightedDiLoCo PEFT delta sync
    global_peft = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones((4, 8), dtype=torch.float32),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros((8, 4), dtype=torch.float32),
    }

    for cls, expected_bin in (
        (LlamaFactoryBackend, "llamafactory-cli"),
        (AxolotlBackend, "accelerate"),
        (TorchTuneBackend, "tune"),
    ):
        # Reject pipeline_1f1b
        with pytest.raises(BackendUnsupportedError):
            cls().validate_plan("sft", "pipeline_1f1b", "cuda")

        seen_cmds: List[List[str]] = []

        def _make_fake_runner(delta_val: float):
            def _run(cmd: List[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(cmd)
                cfg_file = Path(cmd[-1])
                assert cfg_file.is_file()
                text = cfg_file.read_text(encoding="utf-8")
                # Locate output_dir from generated YAML
                out_dir_line = [ln for ln in text.splitlines() if ln.strip().startswith("output_dir:")][0]
                out_dir = Path(json.loads(out_dir_line.split(":", 1)[1].strip()))
                updated = {
                    k: (v + delta_val if "lora_B" in k else v.clone())
                    for k, v in global_peft.items()
                }
                save_file(updated, str(out_dir / "adapter_model.safetensors"))
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            return _run

        be_inst = cls()
        cfg_w0 = TrainerRoundConfig(
            model_id_or_path="base-hf",
            dataset_path="data.jsonl",
            output_dir=tmp_path / cls.name / "w0",
            workload="sft",
            parallelism_mode="weighted_diloco",
            device_backend="cuda",
            steps=5,
            extra={"subprocess_runner": _make_fake_runner(1.0)},
        )
        cfg_w1 = TrainerRoundConfig(
            model_id_or_path="base-hf",
            dataset_path="data.jsonl",
            output_dir=tmp_path / cls.name / "w1",
            workload="sft",
            parallelism_mode="weighted_diloco",
            device_backend="cuda",
            steps=5,
            extra={"subprocess_runner": _make_fake_runner(3.0)},
        )
        next_global, _mom, _ef, results = sync_external_cli_diloco_round(
            be_inst,
            [cfg_w0, cfg_w1],
            global_peft,
            worker_weights=[0.25, 0.75],
            outer_lr=1.0,
            outer_momentum=0.0,
        )
        assert len(seen_cmds) == 2 and seen_cmds[0][0] == expected_bin
        # Weighted average delta = 0.25 * 1.0 + 0.75 * 3.0 = 2.5
        b_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
        assert torch.allclose(next_global[b_key], torch.full((8, 4), 2.5), atol=1e-5)
        assert all(r.config_path is not None and r.config_path.is_file() for r in results)


# ---------------------------------------------------------------------------
# 4. Canonical PEFT Gather/Reload, Streaming BF16 Merge, GGUF & Ollama -llama-router Guard
# ---------------------------------------------------------------------------


def test_canonical_peft_reload_streaming_bf16_merge_and_ollama_guards(tmp_path: Path) -> None:
    # Build tiny HF model, save sharded safetensors to disk
    base = _make_tiny_llama(seed=77)
    base_dir = tmp_path / "base_hf"
    base_dir.mkdir()
    sd = base.state_dict()
    keys = list(sd.keys())
    half = len(keys) // 2
    shard1 = {k: sd[k].detach().cpu().contiguous() for k in keys[:half]}
    shard2 = {k: sd[k].detach().cpu().contiguous() for k in keys[half:]}
    save_file(shard1, str(base_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(base_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    base.config.save_pretrained(base_dir)

    # Create PEFT model, perturb weights, wrap keys with stage prefixes to test canonical gather
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=16,
        use_rslora=True,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(copy.deepcopy(base), lora_cfg)
    _mutate_lora_weights_nonzero(peft_model)

    stage0_sd = {}
    stage1_sd = {}
    for k, v in peft_model.state_dict().items():
        if "lora_" not in k:
            continue
        if ".layers.0." in k:
            stage0_sd[f"stages.0.{k}"] = v
        else:
            stage1_sd[f"module.stage_module.{k}"] = v

    adapter_dir = save_canonical_peft_adapter(
        [stage0_sd, stage1_sd],
        {
            "r": 4,
            "lora_alpha": 16,
            "use_rslora": True,
            "target_modules": ["q_proj", "v_proj"],
            "bias": "none",
        },
        tmp_path / "canonical_peft",
    )
    saved_keys = set(load_file(str(adapter_dir / "adapter_model.safetensors")).keys())
    assert all(k.startswith("base_model.model.") and ".default." not in k for k in saved_keys)
    assert all(not k.startswith("stages.") for k in saved_keys)

    # Real vanilla peft PeftModel.from_pretrained reload verification!
    loaded_count, max_diff = verify_peft_reload(copy.deepcopy(base), adapter_dir)
    assert loaded_count == len(saved_keys) == 8  # 2 layers * 2 projs * (A + B)
    assert max_diff <= 1e-6

    # Streaming layer-by-layer BF16 merge matches exact dense W + (alpha / sqrt(r)) * (B @ A)
    merged_dir, pair_count = streaming_merge_bf16(base_dir, adapter_dir, tmp_path / "merged_bf16")
    assert pair_count == 4
    assert (merged_dir / "config.json").is_file()
    assert (merged_dir / "model.safetensors.index.json").is_file()

    merged_all: Dict[str, torch.Tensor] = {}
    for shard_name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        merged_all.update(load_file(str(merged_dir / shard_name)))

    scale = compute_lora_scale(16.0, 4, use_rslora=True)
    assert scale == pytest.approx(8.0)
    peft_saved = load_file(str(adapter_dir / "adapter_model.safetensors"))
    q0_key = "model.layers.0.self_attn.q_proj.weight"
    a0 = peft_saved["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    b0 = peft_saved["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]
    expected_q0 = (sd[q0_key].float() + scale * (b0.float() @ a0.float())).to(torch.bfloat16)
    assert merged_all[q0_key].dtype == torch.bfloat16
    assert torch.equal(merged_all[q0_key], expected_q0)

    # GGUF conversion invokes convert_hf_to_gguf.py cleanly
    fake_script = tmp_path / "convert_hf_to_gguf.py"
    fake_script.write_text("# stub\n", encoding="utf-8")
    captured_cmd: List[str] = []

    def _fake_gguf_runner(cmd: List[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"GGUF")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    gguf_out = convert_hf_to_gguf(
        merged_dir, tmp_path / "out.gguf", outtype="bf16", convert_script=fake_script, runner=_fake_gguf_runner
    )
    assert gguf_out.is_file() and "--outtype" in captured_cmd and "bf16" in captured_cmd

    # Ollama -llama-router guard REJECTS -llama-router, ACCEPTS native Ollama, uses FROM <merged.gguf>
    class _FakeResp:
        def __init__(self, payload: Dict[str, Any]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    with pytest.raises(LlamaRouterExportError):
        assert_not_llama_router(
            "http://127.0.0.1:11434",
            opener=lambda url, timeout=10: _FakeResp({"version": "0.40.22-llama-router"}),
        )

    assert assert_not_llama_router(
        "http://127.0.0.1:11434",
        opener=lambda url, timeout=10: _FakeResp({"version": "0.40.22"}),
    ) == "0.40.22"

    ollama_cmds: List[List[str]] = []
    mf_path = register_ollama_model(
        gguf_out,
        "oflo-candidate:latest",
        ollama_url="http://127.0.0.1:11434",
        modelfile_dir=tmp_path,
        parameters={"temperature": 0},
        live_tag="oflo-live:latest",
        opener=lambda url, timeout=10: _FakeResp({"version": "0.40.22"}),
        runner=lambda cmd, **_kw: (ollama_cmds.append(cmd) or subprocess.CompletedProcess(cmd, 0, "success", "")),
    )
    mf_text = mf_path.read_text(encoding="utf-8")
    assert f"FROM {gguf_out.as_posix()}" in mf_text
    assert "ADAPTER " not in mf_text
    assert ollama_cmds and ollama_cmds[0][1] == "create" and ollama_cmds[0][2] == "oflo-candidate:latest"


# ---------------------------------------------------------------------------
# 5. Oflo Bridge: 10-Pattern Redaction, Non-Destructive Cursor, MonitorModels.cs & RunLock
# ---------------------------------------------------------------------------


def test_oflo_bridge_10_pattern_redaction_inbox_cursor_status_and_lock(tmp_path: Path) -> None:
    assert len(REDACTION_PATTERNS) == 10

    secret_samples = [
        ("pem_private_key", "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n-----END RSA PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"),
        ("db_connection_string", "url=postgresql://admin:s3cr3tP4ss@db.internal:5432/prod", "postgresql://[REDACTED_DB_URI]"),
        ("anthropic_sk_ant", "key=sk-ant-api03-abcdefghijklmnopqrstuvwx", "[REDACTED_ANTHROPIC_KEY]"),
        ("openai_sk", "token=sk-proj-abcdefghijklmnopqrstuvwxyz123456", "[REDACTED_API_KEY]"),
        ("google_aiza", "AIzaSyD1234567890abcdefghijklmnopqrstuvwx", "[REDACTED_GOOGLE_KEY]"),
        ("github_pat", "ghp_1234567890abcdefghijklmnopqrstuvwxyz", "[REDACTED_GITHUB_TOKEN]"),
        ("aws_akia", "aws=AKIAIOSFODNN7EXAMPLE", "[REDACTED_AWS_KEY]"),
        ("jwt", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c", "[REDACTED_JWT]"),
        ("bearer_token", "Authorization: Bearer super_secret_token_value_12345", "Bearer [REDACTED_TOKEN]"),
        ("password_assignment", 'password="MyTopSecretPassword!"', "password=[REDACTED_SECRET]"),
    ]
    for _name, raw_text, expected_marker in secret_samples:
        redacted, hits = redact_secrets(raw_text)
        assert hits >= 1, f"Pattern {_name} failed to match"
        assert expected_marker in redacted, f"Pattern {_name} missing marker {expected_marker!r} in {redacted!r}"

    # Non-destructive sidecar cursor reader for training-inbox.jsonl
    inbox = tmp_path / "training-inbox.jsonl"
    rec1 = {"prompt": "Connect using sk-ant-api03-abcdefghijklmnopqrstuvwx", "response": "Done"}
    rec2 = {"prompt": "Second prompt", "response": "AKIAIOSFODNN7EXAMPLE"}
    original_bytes = (json.dumps(rec1) + "\n" + json.dumps(rec2) + "\n").encode("utf-8")
    inbox.write_bytes(original_bytes)

    reader = InboxCursorReader(inbox, tmp_path / "training-inbox.cursor.json")
    rows, hits = reader.consume_new_records()
    assert len(rows) == 2 and hits == 2
    assert "[REDACTED_ANTHROPIC_KEY]" in rows[0]["prompt"]
    assert "[REDACTED_AWS_KEY]" in rows[1]["response"]
    # Original training-inbox.jsonl MUST remain byte-for-byte untouched!
    assert inbox.read_bytes() == original_bytes

    # Subsequent read with no new lines yields 0 rows
    rows_again, hits_again = reader.consume_new_records()
    assert rows_again == [] and hits_again == 0

    # Appending a duplicate + a new row returns only the new row
    rec3 = {"prompt": "Third unique", "response": "Ok"}
    with inbox.open("ab") as fh:
        fh.write((json.dumps(rec2) + "\n" + json.dumps(rec3) + "\n").encode("utf-8"))
    rows_inc, _ = reader.consume_new_records()
    assert len(rows_inc) == 1 and rows_inc[0]["prompt"] == "Third unique"

    # Atomic training-status.json matching MonitorModels.cs + live --host-pid
    state_dir = tmp_path / "state"
    fake_host_pid = os.getpid()
    bridge = OfloStatusBridge(
        state_dir / "training-status.json",
        host_pid=fake_host_pid,
        run_id="run-unit-1",
        base_model_label="Qwen/Qwen3-8B",
    )
    snap = TelemetrySnapshot(
        run_id="run-unit-1",
        state="running",
        workload="grpo",
        trainer_backend="native",
        parallelism_mode="pipeline_1f1b",
        step=10,
        total_steps=100,
        loss=0.45,
        eval_loss=0.51,
        grad_norm=0.82,
        learning_rate=2e-4,
        tokens_per_sec=1450.5,
        workload_metrics={
            "grpo_mean_reward": 0.78,
            "grpo_pass_rate": 0.75,
            "grpo_kl_divergence": 0.012,
        },
        nodes=[
            NodeTelemetry(
                node_id="n0",
                hostname="ServerPC",
                role="coordinator",
                backend="cuda",
                device_name="RTX 5080",
                utilization_pct=96.0,
                mem_used_mb=14500,
                mem_total_mb=16384,
                link_class="direct_ethernet",
                rtt_ms=0.3,
                goodput_mbps=2400.0,
                stage_index=0,
                layer_range=[0, 16],
            ),
            NodeTelemetry(
                node_id="n1",
                hostname="WorkerPC",
                role="worker",
                backend="rocm",
                device_name="RX 7900 XTX",
                utilization_pct=92.0,
                mem_used_mb=20100,
                mem_total_mb=24576,
                link_class="direct_ethernet",
                rtt_ms=0.3,
                goodput_mbps=2400.0,
                stage_index=1,
                layer_range=[16, 32],
            ),
        ],
        cluster_error="",
        degraded_solo_reason=None,
        host_pid=fake_host_pid,
    )
    written = bridge.write_snapshot(snap, fresh_session=True, datasets=["pack_a"])
    on_disk = json.loads((state_dir / "training-status.json").read_text(encoding="utf-8"))
    assert MONITOR_TRAINING_STATUS_KEYS.issubset(set(on_disk.keys()))
    assert on_disk["pid"] == fake_host_pid
    assert on_disk["parallelismMode"] == "pipeline_1f1b"
    assert on_disk["clusterTrainingActive"] is True
    assert on_disk["combinedVramMb"] == 16384 + 24576
    assert on_disk["participatingNodes"] == ["ServerPC", "WorkerPC"]
    assert on_disk["grpoMeanReward"] == pytest.approx(0.78)
    assert on_disk["grpoKlDivergence"] == pytest.approx(0.012)
    assert on_disk["evalLoss"] == on_disk["testingLoss"] == pytest.approx(0.51)
    assert on_disk["containerEngine"] is True
    assert on_disk["trainerBackend"] == "native"
    assert len(on_disk["devices"]) == 2
    assert written["step"] == 10

    # run-lock.json lifecycle & concurrent protection
    with RunLockManager(state_dir, "run-unit-1", host_pid=fake_host_pid) as lock:
        lock_data = json.loads((state_dir / "run-lock.json").read_text(encoding="utf-8"))
        assert lock_data["pid"] == fake_host_pid
        assert lock_data["runId"] == "run-unit-1"
        with pytest.raises(RunLockError):
            RunLockManager(state_dir, "run-other-2", host_pid=fake_host_pid).acquire()
    assert not (state_dir / "run-lock.json").exists()


# ---------------------------------------------------------------------------
# 6. :29520 Telemetry HTTP/SSE Server + Bearer Auth + CLI Tests
# ---------------------------------------------------------------------------


def test_telemetry_server_http_sse_and_bearer_stop() -> None:
    token = generate_cluster_token()
    stopped = threading.Event()
    hub = TelemetryHub(run_id="run-sse-1", auth_token=token, on_stop=stopped.set, keepalive_sec=1.0)

    with TelemetryServer(hub, host="127.0.0.1", port=0) as srv:
        base = srv.base_url

        # /health
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            h = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and h["ok"] is True and h["run_id"] == "run-sse-1"

        # /api/v1/plan returns 404 before plan is set, then 200 after set_plan
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/v1/plan", timeout=5)
        assert exc_info.value.code == 404

        hub.set_plan({"plan_id": "plan-1", "parallelism_mode": "pipeline_1f1b"})
        with urllib.request.urlopen(f"{base}/api/v1/plan", timeout=5) as r:
            p = json.loads(r.read().decode("utf-8"))
            assert p["plan_id"] == "plan-1"

        # / embedded HTML monitor
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200 and "EventSource" in html and "/api/v1/events" in html

        # /api/v1/events SSE live stream receives initial + pushed status + error
        received: List[Dict[str, Any]] = []
        sse_ready = threading.Event()

        def _sse_reader() -> None:
            with urllib.request.urlopen(f"{base}/api/v1/events", timeout=5) as resp:
                assert "text/event-stream" in resp.headers.get("Content-Type", "")
                sse_ready.set()
                cur_event = ""
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if line.startswith("event:"):
                        cur_event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        received.append({"event": cur_event, "data": json.loads(line.split(":", 1)[1].strip())})
                        if len(received) >= 3:
                            break

        t = threading.Thread(target=_sse_reader, daemon=True)
        t.start()
        assert sse_ready.wait(timeout=3.0)
        time.sleep(0.05)
        hub.update_status({"state": "running", "step": 7, "loss": 0.42})
        hub.emit_error("Peer worker disconnected on :29510")
        t.join(timeout=4.0)

        assert len(received) >= 3
        assert received[0]["event"] == "status"
        assert any(ev["event"] == "status" and ev["data"].get("step") == 7 for ev in received)
        assert any(ev["event"] == "error" and "29510" in ev["data"].get("message", "") for ev in received)

        # POST /api/v1/stop rejects missing or bad Bearer token (401), accepts valid token (200)
        for bad_headers in ({}, {"Authorization": "Bearer wrong-token"}):
            req = urllib.request.Request(f"{base}/api/v1/stop", method="POST", headers=bad_headers)
            with pytest.raises(urllib.error.HTTPError) as err_401:
                urllib.request.urlopen(req, timeout=5)
            assert err_401.value.code == 401
        assert not stopped.is_set()

        ok_req = urllib.request.Request(
            f"{base}/api/v1/stop",
            method="POST",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(ok_req, timeout=5) as resp:
            stop_body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200 and stop_body["stop_requested"] is True
        assert stopped.is_set()


def test_cli_subcommands_token_loading_and_signal_checkpoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Doctor --json works end-to-end
    rc = cli_main(["doctor", "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is True
    assert len(doc["trainer_backends"]) == 6

    # Up --dry-run with token env-file + bridge state dir
    token = generate_cluster_token()
    tok_file = write_token_env_file(tmp_path / "cluster.env", token)
    state_dir = tmp_path / "oflo_state"
    rc_up = cli_main(
        [
            "up",
            "--model",
            "tiny-model",
            "--output-dir",
            str(tmp_path / "run_out"),
            "--workload",
            "dpo",
            "--trainer-backend",
            "native",
            "--parallelism",
            "solo",
            "--telemetry-port",
            "0",
            "--token-file",
            str(tok_file),
            "--host-pid",
            str(os.getpid()),
            "--oflo-state-dir",
            str(state_dir),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_up == 0
    up_out = json.loads(capsys.readouterr().out)
    assert up_out["dry_run"] is True and up_out["workload"] == "dpo"
    assert (state_dir / "training-status.json").is_file()
    assert not (state_dir / "run-lock.json").exists()

    # CLI status & stop against live TelemetryServer using --token-file
    stopped = threading.Event()
    hub = TelemetryHub(run_id="run-cli-1", auth_token=token, on_stop=stopped.set)
    with TelemetryServer(hub, host="127.0.0.1", port=0) as srv:
        assert cli_main(["status", "--url", srv.base_url, "--json"]) == 0
        st_out = json.loads(capsys.readouterr().out)
        assert st_out["run_id"] == "run-cli-1"

        assert cli_main(["stop", "--url", srv.base_url, "--token-file", str(tok_file), "--json"]) == 0
        stop_out = json.loads(capsys.readouterr().out)
        assert stop_out["stop_requested"] is True
        assert stopped.is_set()

    # GracefulShutdownController runs checkpoint callback exactly once on signal
    ckpts: List[str] = []
    ctrl = GracefulShutdownController(on_checkpoint=ckpts.append)
    ctrl.trigger("SIGTERM")
    ctrl.trigger("SIGINT")
    assert ctrl.stop_event.is_set()
    assert ckpts == ["SIGTERM"]


# ---------------------------------------------------------------------------
# 7. Real 2-Stage Asymmetric 1F1B + WeightedDiLoCo Integration (DPO, GRPO, External CLI)
# ---------------------------------------------------------------------------


def test_dpo_grpo_pipeline_1f1b_and_weighted_diloco_integration(tmp_path: Path) -> None:
    """Prove lockstep DPO (with SQLite ref cache), GRPO (stage-local KV decode), and
    External CLI PEFT delta sync over real loopback NatTcpTransport + Asymmetric1F1BEngine + WeightedDiLoCoEngine.
    """
    from oflo_train.engine.diloco import WeightedDiLoCoEngine
    from oflo_train.engine.pipeline_1f1b import Asymmetric1F1BEngine
    from oflo_train.model.introspect import inspect_hf_config
    from oflo_train.model.stage_loader import load_pipeline_stage
    from oflo_train.schemas import LoraConfigSpec
    from oflo_train.trainer_backends.external_cli import run_external_cli_with_diloco_engine
    from oflo_train.transport.nat_tcp import NatTcpTransport

    base_model = _make_tiny_llama(seed=303)
    spec = inspect_hf_config(base_model.config)
    lora_spec = LoraConfigSpec(
        r=4,
        alpha=8,
        dropout=0.0,
        use_rslora=True,
        target_modules=["q_proj", "v_proj"],
    )
    stage0 = load_pipeline_stage(
        spec,
        stage_index=0,
        num_stages=2,
        layer_start=0,
        layer_end=1,
        device="cpu",
        compute_dtype="fp32",
        lora_config=lora_spec,
        source_model=base_model,
    )
    stage1 = load_pipeline_stage(
        spec,
        stage_index=1,
        num_stages=2,
        layer_start=1,
        layer_end=2,
        device="cpu",
        compute_dtype="fp32",
        lora_config=lora_spec,
        source_model=base_model,
    )
    _mutate_lora_weights_nonzero(stage0)
    _mutate_lora_weights_nonzero(stage1)

    tok = generate_cluster_token()
    t0 = NatTcpTransport(
        rank=0,
        world_size=2,
        token=tok,
        bind_host="127.0.0.1",
        data_port=0,
        listen=True,
        fwd_codec="fp32_raw",
        bwd_codec="fp32_raw",
        coll_codec="fp32_raw",
    )
    t1 = NatTcpTransport(
        rank=1,
        world_size=2,
        token=tok,
        listen=False,
        peer_endpoints={0: ("127.0.0.1", t0.bound_port)},
        fwd_codec="fp32_raw",
        bwd_codec="fp32_raw",
        coll_codec="fp32_raw",
    )
    try:
        t0.wait_until_connected(timeout_sec=10.0)
        t1.wait_until_connected(timeout_sec=10.0)

        eng0 = Asymmetric1F1BEngine(stage0, t0, lr=1e-3, enforce_min_microbatches=False, fwd_codec="fp32_raw", bwd_codec="fp32_raw")
        eng1 = Asymmetric1F1BEngine(stage1, t1, lr=1e-3, enforce_min_microbatches=False, fwd_codec="fp32_raw", bwd_codec="fp32_raw")

        torch.manual_seed(41)
        mbs_dpo = []
        for _ in range(4):
            c_ids = torch.randint(3, 60, (1, 8))
            r_ids = torch.randint(3, 60, (1, 8))
            c_lbl = c_ids.clone()
            c_lbl[:, :3] = -100
            r_lbl = r_ids.clone()
            r_lbl[:, :3] = -100
            mbs_dpo.append(
                {
                    "chosen_input_ids": c_ids,
                    "chosen_attention_mask": torch.ones_like(c_ids),
                    "chosen_labels": c_lbl,
                    "rejected_input_ids": r_ids,
                    "rejected_attention_mask": torch.ones_like(r_ids),
                    "rejected_labels": r_lbl,
                }
            )

        cache_db = tmp_path / "pipe_dpo.sqlite"
        ckey = RefCacheKey("w" * 64, "t" * 64, "c" * 64)
        out_pipe: Dict[str, Any] = {}
        errs_pipe: List[BaseException] = []

        def _run_stage(rank: int, eng: Asymmetric1F1BEngine) -> None:
            try:
                cache = RefLogProbCache(cache_db) if rank == 1 else None
                try:
                    dpo = DPOWorkload(DPOWorkloadConfig(beta=0.1), ref_cache=cache, cache_key=ckey if rank == 1 else None)
                    r1 = dpo.step_pipeline_1f1b(eng, mbs_dpo, step_id=1)
                    r2 = dpo.step_pipeline_1f1b(eng, mbs_dpo, step_id=2)
                    out_pipe[f"dpo_r1_{rank}"] = r1
                    out_pipe[f"dpo_r2_{rank}"] = r2
                finally:
                    if cache is not None:
                        cache.close()

                # GRPO 2-stage pipeline decode_wave + ref sweep + clipped 1F1B backward
                grpo = GRPOWorkload(
                    GRPOWorkloadConfig(
                        group_size=2,
                        max_new_tokens=3,
                        decode_microbatch_size=2,
                        temperature=1.0,
                        eos_token_id=2,
                        pad_token_id=0,
                    ),
                    reward_verifier=RewardVerifier([PluginSpec("regex_format", config={"pattern": r"\\boxed\{\d+\}"})]),
                )
                p_ids = torch.tensor([[1, 5, 6, 7]])
                g_res = grpo.step_pipeline_1f1b(eng, p_ids, None, _DummyTokenizer(), [{}], step_id=3)
                out_pipe[f"grpo_{rank}"] = g_res
            except BaseException as exc:
                errs_pipe.append(exc)

        th0 = threading.Thread(target=_run_stage, args=(0, eng0))
        th1 = threading.Thread(target=_run_stage, args=(1, eng1))
        th0.start()
        th1.start()
        th0.join(timeout=30.0)
        th1.join(timeout=30.0)
        assert not errs_pipe, f"Pipeline stage errors: {errs_pipe}"

        assert out_pipe["dpo_r1_1"].workload_metrics["ref_cache_misses"] == 4.0
        assert out_pipe["dpo_r2_1"].workload_metrics["ref_cache_hits"] == 4.0
        assert out_pipe["dpo_r2_1"].workload_metrics["ref_cache_misses"] == 0.0
        # Stage 0 (Coordinator serving :29520 SSE) MUST receive exact cross-stage DPO/GRPO metrics!
        assert out_pipe["dpo_r1_0"].workload_metrics["ref_cache_misses"] == pytest.approx(4.0)
        assert out_pipe["dpo_r2_0"].workload_metrics["ref_cache_hits"] == pytest.approx(4.0)
        assert out_pipe["dpo_r1_0"].workload_metrics["dpo_reward_margin"] == pytest.approx(
            out_pipe["dpo_r1_1"].workload_metrics["dpo_reward_margin"], abs=1e-5
        )
        assert out_pipe["dpo_r1_0"].workload_metrics["dpo_win_accuracy"] == pytest.approx(
            out_pipe["dpo_r1_1"].workload_metrics["dpo_win_accuracy"], abs=1e-5
        )
        assert torch.isfinite(torch.tensor(out_pipe["dpo_r1_1"].loss))
        assert torch.isfinite(torch.tensor(out_pipe["grpo_1"].loss))
        assert out_pipe["grpo_1"].workload_metrics["grpo_mean_reward"] == pytest.approx(1.0)
        assert out_pipe["grpo_1"].workload_metrics["grpo_kl_divergence"] >= 0.0
        assert out_pipe["grpo_0"].workload_metrics["grpo_mean_reward"] == pytest.approx(1.0)
        assert out_pipe["grpo_0"].workload_metrics["grpo_pass_rate"] == pytest.approx(
            out_pipe["grpo_1"].workload_metrics["grpo_pass_rate"], abs=1e-5
        )
        assert out_pipe["grpo_0"].workload_metrics["grpo_kl_divergence"] == pytest.approx(
            out_pipe["grpo_1"].workload_metrics["grpo_kl_divergence"], abs=1e-5
        )

        # WeightedDiLoCoEngine.run_external_round integration with ExternalCliTrainerBackend
        # (uses a fresh NatTcpTransport pair with clean step_id fence starting at 0)
        d_t0 = NatTcpTransport(
            rank=0,
            world_size=2,
            token=tok,
            bind_host="127.0.0.1",
            data_port=0,
            listen=True,
            fwd_codec="fp32_raw",
            bwd_codec="fp32_raw",
            coll_codec="fp32_raw",
        )
        d_t1 = NatTcpTransport(
            rank=1,
            world_size=2,
            token=tok,
            listen=False,
            peer_endpoints={0: ("127.0.0.1", d_t0.bound_port)},
            fwd_codec="fp32_raw",
            bwd_codec="fp32_raw",
            coll_codec="fp32_raw",
        )
        try:
            d_t0.wait_until_connected(timeout_sec=10.0)
            d_t1.wait_until_connected(timeout_sec=10.0)

            anchor = {
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones((4, 8), dtype=torch.float32),
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros((8, 4), dtype=torch.float32),
            }
            dil0 = WeightedDiLoCoEngine(None, d_t0, h_sync=2, outer_lr=1.0, outer_momentum=0.0, coll_codec="fp32_raw")
            dil1 = WeightedDiLoCoEngine(None, d_t1, h_sync=2, outer_lr=1.0, outer_momentum=0.0, coll_codec="fp32_raw")
            dil_out: Dict[int, Any] = {}
            dil_errs: List[BaseException] = []

            def _run_ext_diloco(rank: int, d_eng: WeightedDiLoCoEngine, delta_val: float, steps: int) -> None:
                try:
                    def _fake_cli(cmd: List[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                        cfg_txt = Path(cmd[-1]).read_text(encoding="utf-8")
                        out_line = [ln for ln in cfg_txt.splitlines() if ln.strip().startswith("output_dir:")][0]
                        out_d = Path(json.loads(out_line.split(":", 1)[1].strip()))
                        upd = {k: (v + delta_val if "lora_B" in k else v.clone()) for k, v in anchor.items()}
                        save_file(upd, str(out_d / "adapter_model.safetensors"))
                        return subprocess.CompletedProcess(cmd, 0, "ok", "")

                    cfg = TrainerRoundConfig(
                        model_id_or_path="tiny-hf",
                        dataset_path="data.jsonl",
                        output_dir=tmp_path / f"ext_diloco_r{rank}",
                        workload="sft",
                        parallelism_mode="weighted_diloco",
                        device_backend="cpu",
                        steps=steps,
                        micro_batch_size=1,
                        grad_accum_steps=1,
                        max_seq_len=16,
                        extra={"subprocess_runner": _fake_cli},
                    )
                    sync_res, _r_res = run_external_cli_with_diloco_engine(
                        LlamaFactoryBackend(), cfg, d_eng, anchor
                    )
                    dil_out[rank] = sync_res
                except BaseException as exc:
                    dil_errs.append(exc)

            dt0 = threading.Thread(target=_run_ext_diloco, args=(0, dil0, 1.0, 1))
            dt1 = threading.Thread(target=_run_ext_diloco, args=(1, dil1, 3.0, 3))
            dt0.start()
            dt1.start()
            dt0.join(timeout=20.0)
            dt1.join(timeout=20.0)
            assert not dil_errs, f"WeightedDiLoCo external errors: {dil_errs}"

            b_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
            # Token weights: rank 0 has 16 toks (0.25), rank 1 has 48 toks (0.75) -> synced = 2.5
            assert torch.allclose(dil_out[0].synced_state_dict[b_key], torch.full((8, 4), 2.5), atol=1e-4)
            assert torch.allclose(dil_out[1].synced_state_dict[b_key], torch.full((8, 4), 2.5), atol=1e-4)
        finally:
            d_t1.close()
            d_t0.close()
    finally:
        t1.close()
        t0.close()


def test_cli_real_solo_and_2node_up_join_training_and_peft_export(tmp_path: Path) -> None:
    """Prove `oflo-train up` (Solo & 2-node 1F1B) + `oflo-train join` run real preflight,
    calibration, training steps, live status bridging, and canonical PEFT export reloading in vanilla peft.
    """
    import socket as _sock

    def _free_port() -> int:
        with _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    # Save real tiny 2-layer Llama HF model to disk
    base = _make_tiny_llama(seed=515)
    model_dir = tmp_path / "hf_tiny"
    model_dir.mkdir()
    base.config.save_pretrained(model_dir)
    save_file({k: v.detach().cpu().contiguous() for k, v in base.state_dict().items()}, str(model_dir / "model.safetensors"))

    # 1. Real Solo run (`oflo-train up --expected-nodes 1 --workload sft`)
    solo_out = tmp_path / "solo_run"
    solo_state = tmp_path / "solo_state"
    rc_solo = cli_main(
        [
            "up",
            "--model",
            str(model_dir),
            "--output-dir",
            str(solo_out),
            "--workload",
            "sft",
            "--parallelism",
            "solo",
            "--device",
            "cpu",
            "--expected-nodes",
            "1",
            "--steps",
            "2",
            "--max-seq-len",
            "32",
            "--global-batch-size",
            "2",
            "--lora-r",
            "4",
            "--lora-alpha",
            "8",
            "--telemetry-port",
            "0",
            "--oflo-state-dir",
            str(solo_state),
            "--json",
        ]
    )
    assert rc_solo == 0
    assert (solo_out / "peft" / "adapter_model.safetensors").is_file()
    loaded_solo, max_diff_solo = verify_peft_reload(copy.deepcopy(base), solo_out / "peft")
    assert loaded_solo > 0 and max_diff_solo <= 1e-6
    solo_st = json.loads((solo_state / "training-status.json").read_text(encoding="utf-8"))
    assert solo_st["state"] == "completed" and solo_st["step"] == 2

    # 2. Real 2-node 1F1B run (`oflo-train up` + `oflo-train join` over real fixed TCP ports)
    token = generate_cluster_token()
    tok_file = write_token_env_file(tmp_path / "cluster.env", token)
    ctrl_port = _free_port()
    data_port = _free_port()
    telem_port = _free_port()
    coord_out = tmp_path / "coord_run"
    worker_out = tmp_path / "worker_run"
    coord_state = tmp_path / "coord_state"

    rcs: Dict[str, int] = {}

    def _run_coord() -> None:
        rcs["coord"] = cli_main(
            [
                "up",
                "--model",
                str(model_dir),
                "--output-dir",
                str(coord_out),
                "--workload",
                "dpo",
                "--parallelism",
                "pipeline_1f1b",
                "--device",
                "cpu",
                "--node-id",
                "coord-0",
                "--expected-nodes",
                "2",
                "--bind-host",
                "127.0.0.1",
                "--advertise-ip",
                "127.0.0.1",
                "--control-port",
                str(ctrl_port),
                "--tensor-port",
                str(data_port),
                "--telemetry-port",
                str(telem_port),
                "--steps",
                "2",
                "--max-seq-len",
                "32",
                "--global-batch-size",
                "8",
                "--lora-r",
                "4",
                "--lora-alpha",
                "8",
                "--token-file",
                str(tok_file),
                "--oflo-state-dir",
                str(coord_state),
                "--join-timeout",
                "20",
                "--goodput-probe-bytes",
                "16384",
                "--json",
            ]
        )

    def _run_worker() -> None:
        # Wait briefly for coordinator control server to bind
        time.sleep(0.4)
        rcs["worker"] = cli_main(
            [
                "join",
                "--coordinator",
                f"127.0.0.1:{ctrl_port}",
                "--coordinator-tensor-port",
                str(data_port),
                "--model",
                str(model_dir),
                "--output-dir",
                str(worker_out),
                "--device",
                "cpu",
                "--node-id",
                "worker-1",
                "--advertise-ip",
                "127.0.0.1",
                "--steps",
                "2",
                "--lora-r",
                "4",
                "--lora-alpha",
                "8",
                "--token-file",
                str(tok_file),
                "--join-timeout",
                "20",
                "--goodput-probe-bytes",
                "16384",
                "--json",
            ]
        )

    tc = threading.Thread(target=_run_coord)
    tw = threading.Thread(target=_run_worker)
    tc.start()
    tw.start()
    tc.join(timeout=45.0)
    tw.join(timeout=45.0)

    assert rcs.get("coord") == 0, f"Coordinator failed: {rcs}"
    assert rcs.get("worker") == 0, f"Worker failed: {rcs}"
    assert (coord_out / "peft" / "adapter_model.safetensors").is_file()
    loaded_2n, max_diff_2n = verify_peft_reload(copy.deepcopy(base), coord_out / "peft")
    assert loaded_2n > 0 and max_diff_2n <= 1e-6

    coord_st = json.loads((coord_state / "training-status.json").read_text(encoding="utf-8"))
    assert coord_st["state"] == "completed"
    assert coord_st["parallelismMode"] == "pipeline_1f1b"
    assert coord_st["step"] == 2
    assert coord_st["dpoRewardMargin"] is not None
    assert coord_st["dpoWinAccuracy"] is not None



"""Unit tests for model introspection, selective stage loading, chunked CE, and 3-pass calibrator."""

from __future__ import annotations

import json
from pathlib import Path

import peft
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import (
    Gemma2Config,
    GPT2Config,
    GPTNeoXConfig,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
)

from oflo_train.backends.cpu import CpuBackend
from oflo_train.backends.cuda import CudaBackend
from oflo_train.model.calibrator import (
    DeviceSlot,
    OomRecoveryController,
    calibrate_cluster,
    compute_stage_kv_cache_mb,
    estimate_probe_from_device_spec,
    run_pass1_two_layer_probe,
    solve_1f1b_partition_dp,
)
from oflo_train.model.introspect import (
    compute_model_parity_digest,
    inspect_hf_config,
    inspect_hf_model,
)
from oflo_train.model.stage_loader import (
    build_peft_lora_config,
    chunked_causal_lm_loss,
    chunked_linear_cross_entropy,
    chunked_token_logprobs,
    load_pipeline_stage,
)
from oflo_train.schemas import (
    AdvertisedEndpoint,
    DeviceDescriptor,
    LoraConfigSpec,
    NodeCapability,
)


def _tiny_llama_config(*, num_layers: int = 4, tie_word_embeddings: bool = False) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=tie_word_embeddings,
    )


def _large_synthetic_llama_config(*, num_layers: int = 32, hidden_size: int = 4096) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=128256,
        hidden_size=hidden_size,
        intermediate_size=int(hidden_size * 3.5),
        num_hidden_layers=num_layers,
        num_attention_heads=32,
        num_key_value_heads=8,
        max_position_embeddings=8192,
        tie_word_embeddings=False,
    )


def _make_node(
    node_id: str,
    devices: list[DeviceDescriptor],
    *,
    role: str = "worker",
    os_family: str = "linux",
    ip: str = "192.168.10.10",
    link_class: str = "lan_ethernet",
    link_speed_mbps: float = 1000.0,
) -> NodeCapability:
    return NodeCapability(
        node_id=node_id,
        hostname=node_id,
        role=role,  # type: ignore[arg-type]
        os_family=os_family,  # type: ignore[arg-type]
        runtime_mode="docker_nat" if os_family != "macos" else "native",
        devices=devices,
        ram_total_mb=32768,
        ram_free_mb=24576,
        advertised_endpoints=[
            AdvertisedEndpoint(
                ip=ip,
                link_class=link_class,  # type: ignore[arg-type]
                nic_name="eth0",
                link_speed_mbps=link_speed_mbps,
            )
        ],
        container_image_digest="sha256:testimage0001",
        torch_version=torch.__version__,
    )


# ---------------------------------------------------------------------------
# 1. Zero-monkey-patch HF Introspection & ModelParityDigest
# ---------------------------------------------------------------------------


def test_introspect_multi_family_architectures_and_hybrid_masks() -> None:
    llama_spec = inspect_hf_config(_tiny_llama_config(num_layers=4))
    assert llama_spec.backbone_attr == "model"
    assert llama_spec.layers_attr == "layers"
    assert llama_spec.embed_attr == "embed_tokens"
    assert llama_spec.norm_attr == "norm"
    assert llama_spec.lm_head_attr == "lm_head"
    assert llama_spec.num_layers == 4
    assert "rotary_emb" in llama_spec.rotary_attrs
    assert llama_spec.layer_call_spec.accepts_position_embeddings is True
    assert {"q_proj", "k_proj", "v_proj", "o_proj"}.issubset(set(llama_spec.linear_target_modules))

    qwen_spec = inspect_hf_config(
        Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    )
    assert qwen_spec.backbone_attr == "model"
    assert qwen_spec.layers_attr == "layers"
    assert qwen_spec.num_layers == 4

    gpt2_spec = inspect_hf_config(
        GPT2Config(vocab_size=256, n_embd=64, n_layer=3, n_head=4, bos_token_id=1, eos_token_id=2)
    )
    assert gpt2_spec.backbone_attr == "transformer"
    assert gpt2_spec.layers_attr == "h"
    assert gpt2_spec.embed_attr == "wte"
    assert gpt2_spec.pos_embed_attr == "wpe"
    assert gpt2_spec.norm_attr == "ln_f"
    assert gpt2_spec.num_layers == 3

    neox_spec = inspect_hf_config(
        GPTNeoXConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            intermediate_size=128,
        )
    )
    assert neox_spec.backbone_attr == "gpt_neox"
    assert neox_spec.layers_attr == "layers"
    assert neox_spec.embed_attr == "embed_in"
    assert neox_spec.norm_attr == "final_layer_norm"
    assert neox_spec.num_layers == 3

    gemma2_spec = inspect_hf_config(
        Gemma2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            sliding_window=32,
            final_logit_softcapping=30.0,
        )
    )
    assert gemma2_spec.hybrid_layer_types is not None
    assert "sliding_attention" in gemma2_spec.hybrid_layer_types
    assert "full_attention" in gemma2_spec.hybrid_layer_types
    assert gemma2_spec.layer_call_spec.uses_sliding_window is True
    assert gemma2_spec.logit_softcap == pytest.approx(30.0)


def test_model_parity_digest_detects_mismatches(tmp_path: Path) -> None:
    cfg = _tiny_llama_config(num_layers=2)
    model = LlamaForCausalLM(cfg)
    model_dir = tmp_path / "m1"
    model_dir.mkdir()
    cfg.save_pretrained(model_dir)
    save_file({k: v.contiguous().cpu() for k, v in model.state_dict().items()}, str(model_dir / "model.safetensors"))
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
        encoding="utf-8",
    )

    spec = inspect_hf_model(model_dir)
    lora_a = LoraConfigSpec(r=8, alpha=16, target_modules=["q_proj", "v_proj"])
    lora_b = LoraConfigSpec(r=16, alpha=32, target_modules=["q_proj", "v_proj"])

    d1 = compute_model_parity_digest(model_dir, spec=spec, lora_config=lora_a, container_image_digest="img-1")
    d2 = compute_model_parity_digest(model_dir, spec=spec, lora_config=lora_a, container_image_digest="img-1")
    assert d1.diff(d2) == []

    d_lora = compute_model_parity_digest(model_dir, spec=spec, lora_config=lora_b, container_image_digest="img-1")
    assert d1.diff(d_lora) == ["lora_config_sha256"]

    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "CHANGED_TEMPLATE"}),
        encoding="utf-8",
    )
    d_ct = compute_model_parity_digest(model_dir, spec=spec, lora_config=lora_a, container_image_digest="img-1")
    assert set(d1.diff(d_ct)) == {"tokenizer_sha256", "chat_template_sha256"}


# ---------------------------------------------------------------------------
# 2. Selective Safetensors Shard Loading, PEFT 1-GPU Key Parity & Chunked CE
# ---------------------------------------------------------------------------


def test_selective_safetensors_sharded_load_and_peft_key_parity(tmp_path: Path) -> None:
    torch.manual_seed(123)
    cfg = _tiny_llama_config(num_layers=4, tie_word_embeddings=True)
    full_model = LlamaForCausalLM(cfg).eval()

    # Write 2 shards: shard-0 holds embed + layers 0..1; shard-1 holds layers 2..3 + norm
    # Omit lm_head.weight to verify tied-embedding fallback from embed_tokens.weight!
    sd = {k: v.detach().cpu().contiguous() for k, v in full_model.state_dict().items()}
    shard0: dict[str, torch.Tensor] = {}
    shard1: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    for k, v in sd.items():
        if k == "lm_head.weight":
            continue
        if k.startswith("model.embed_tokens") or k.startswith("model.layers.0.") or k.startswith("model.layers.1."):
            shard0[k] = v
            weight_map[k] = "model-00001-of-00002.safetensors"
        else:
            shard1[k] = v
            weight_map[k] = "model-00002-of-00002.safetensors"

    model_dir = tmp_path / "sharded_llama"
    model_dir.mkdir()
    cfg.save_pretrained(model_dir)
    save_file(shard0, str(model_dir / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(model_dir / "model-00002-of-00002.safetensors"))
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    spec = inspect_hf_model(model_dir)
    lora_spec = LoraConfigSpec(r=4, alpha=8, dropout=0.0, use_rslora=True, target_modules=["q_proj", "v_proj"])

    stage0 = load_pipeline_stage(
        spec,
        stage_index=0,
        num_stages=2,
        layer_start=0,
        layer_end=2,
        device="cpu",
        compute_dtype="fp32",
        lora_config=lora_spec,
    )
    stage1 = load_pipeline_stage(
        spec,
        stage_index=1,
        num_stages=2,
        layer_start=2,
        layer_end=4,
        device="cpu",
        compute_dtype="fp32",
        lora_config=lora_spec,
    )

    # Verify exact 1-GPU PEFT key parity against official peft.get_peft_model
    ref_peft = peft.get_peft_model(
        LlamaForCausalLM(cfg),
        build_peft_lora_config(lora_spec, default_target_modules=spec.linear_target_modules),
    )
    expected_keys = set(peft.get_peft_model_state_dict(ref_peft).keys())
    gathered_keys = set(stage0.adapter_state_dict().keys()) | set(stage1.adapter_state_dict().keys())
    assert gathered_keys == expected_keys
    assert set(stage0.adapter_state_dict().keys()).isdisjoint(set(stage1.adapter_state_dict().keys()))

    # Verify stage0 -> stage1 forward matches full base model exactly when adapters disabled!
    inp = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.long)
    with torch.no_grad():
        full_logits = full_model(input_ids=inp).logits
        with stage0.disable_adapters(), stage1.disable_adapters():
            out0 = stage0(input_ids=inp)
            out1 = stage1(hidden_states=out0.hidden_states, return_logits=True)
            assert out1.logits is not None
            assert torch.allclose(out1.logits, full_logits, atol=1e-5, rtol=1e-5)


def test_512_token_chunked_linear_cross_entropy_exact_fwd_and_bwd() -> None:
    torch.manual_seed(7)
    # 1300 tokens > 2 * 512 so 3 chunks are exercised with mixed ignore_index=-100
    bsz, seq_len, hidden, vocab = 2, 651, 32, 128
    h_ref = torch.randn(bsz, seq_len, hidden, dtype=torch.float32, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)

    lm_ref = nn.Linear(hidden, vocab, bias=True)
    lm_chk = nn.Linear(hidden, vocab, bias=True)
    lm_chk.load_state_dict(lm_ref.state_dict())

    labels = torch.randint(0, vocab, (bsz, seq_len), dtype=torch.long)
    labels[:, :10] = -100
    labels[1, 500:530] = -100  # Spans a 512-token chunk boundary

    # Exact reference with logit_softcap
    softcap = 30.0
    shift_h = h_ref[:, :-1, :].reshape(-1, hidden)
    shift_y = labels[:, 1:].reshape(-1)
    logits_ref = softcap * torch.tanh(lm_ref(shift_h) / softcap)
    loss_ref = F.cross_entropy(logits_ref, shift_y, ignore_index=-100, reduction="mean")
    loss_ref.backward()

    # Chunked 512-token CE
    loss_chk, valid_tok = chunked_causal_lm_loss(
        h_chk,
        lm_chk,
        labels,
        chunk_size=512,
        reduction="mean",
        logit_softcap=softcap,
    )
    loss_chk.backward()

    assert valid_tok == int((shift_y != -100).sum().item())
    assert torch.allclose(loss_chk, loss_ref, atol=1e-5, rtol=1e-5)
    assert h_chk.grad is not None and h_ref.grad is not None
    assert torch.allclose(h_chk.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert lm_chk.weight.grad is not None and lm_ref.weight.grad is not None
    assert torch.allclose(lm_chk.weight.grad, lm_ref.weight.grad, atol=1e-5, rtol=1e-5)
    assert lm_chk.bias.grad is not None and lm_ref.bias.grad is not None
    assert torch.allclose(lm_chk.bias.grad, lm_ref.bias.grad, atol=1e-5, rtol=1e-5)

    # Also verify chunked_token_logprobs exactness for DPO/GRPO
    with torch.no_grad():
        lp_chunk = chunked_token_logprobs(h_chk, lm_chk, labels.clamp(min=0), chunk_size=512, temperature=0.8)
        lp_ref = F.log_softmax(lm_ref(h_ref[:, :-1, :]) / 0.8, dim=-1).gather(
            -1, labels[:, 1:].clamp(min=0).unsqueeze(-1)
        ).squeeze(-1)
        assert torch.allclose(lp_chunk, lp_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for NF4 QLoRA stage test")
def test_cuda_nf4_stage_loading() -> None:
    cfg = _tiny_llama_config(num_layers=2)
    model = LlamaForCausalLM(cfg)
    spec = inspect_hf_config(cfg)
    lora_spec = LoraConfigSpec(r=4, alpha=8, target_modules=["q_proj", "v_proj"])
    cuda_backend = CudaBackend()

    stage = load_pipeline_stage(
        spec,
        stage_index=0,
        num_stages=1,
        layer_start=0,
        layer_end=2,
        device="cuda:0",
        compute_dtype="bf16",
        quantization_mode="nf4",
        lora_config=lora_spec,
        source_model=model,
        backend=cuda_backend,
    )
    assert stage.quantization_mode == "nf4"
    inp = torch.randint(0, cfg.vocab_size, (1, 16), device="cuda:0")
    out = stage(input_ids=inp, labels=inp.clone())
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()


# ---------------------------------------------------------------------------
# 3. Hardware-Agnostic 3-Pass Calibrator Multi-Hardware Matrix
# ---------------------------------------------------------------------------


def _make_parity(spec) -> object:
    return compute_model_parity_digest(
        "synthetic-llm",
        spec=spec,
        lora_config=LoraConfigSpec(),
        container_image_digest="sha256:testimage0001",
    )


def test_calibrator_blackwell_plus_rocm_mixed_vendor() -> None:
    # 32-layer ~8B-class model in BF16 (~16GB weights) -> needs 1F1B across 16GB Blackwell + 24GB ROCm
    cfg = _large_synthetic_llama_config(num_layers=32, hidden_size=4096)
    spec = inspect_hf_config(cfg)
    parity = _make_parity(spec)

    blackwell = DeviceDescriptor(
        device_index=0,
        backend="cuda",
        device_name="NVIDIA GeForce RTX 5080",
        device_uuid="GPU-blackwell-0",
        arch_tag="sm_120",
        mem_total_mb=16384,
        mem_free_mb=15600,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        mem_ceiling_ratio=0.90,
    )
    rocm = DeviceDescriptor(
        device_index=0,
        backend="rocm",
        device_name="AMD Radeon RX 7900 XTX",
        device_uuid="GPU-rocm-0",
        arch_tag="gfx1100",
        mem_total_mb=24576,
        mem_free_mb=23500,
        supports_bf16=True,
        supports_fp8=False,
        supports_nf4=True,
        mem_ceiling_ratio=0.90,
    )
    nodes = [
        _make_node("coord-blackwell", [blackwell], role="coordinator", ip="192.168.1.10"),
        _make_node("worker-rocm", [rocm], role="worker", ip="192.168.1.11"),
    ]
    report = calibrate_cluster(
        spec,
        nodes,
        parity=parity,
        workload="sft",
        requested_parallelism="auto",
        prefer_qlora=False,
        max_seq_len=1024,
        global_batch_size=16,
        goodput_mbps=1000.0,
        link_class="lan_ethernet",
    )
    plan = report.plan
    assert plan.parallelism_mode == "pipeline_1f1b"
    assert plan.compute_dtype == "bf16"
    # Mixed vendor MUST NOT negotiate vendor-locked FP8 codecs!
    assert plan.transport.fwd_codec == "int8_block"
    assert plan.transport.bwd_codec == "int8_block"
    assert plan.num_microbatches >= 8
    # Contiguous full layer coverage [0, 32)
    assert plan.device_assignments[0].layer_start == 0
    assert plan.device_assignments[0].layer_end == plan.device_assignments[1].layer_start
    assert plan.device_assignments[1].layer_end == 32
    # 24GB ROCm should receive >= layers compared to 16GB Blackwell
    assert plan.device_assignments[1].num_layers >= plan.device_assignments[0].num_layers


def test_calibrator_turing_fp16_plus_ampere_bf16() -> None:
    cfg = _large_synthetic_llama_config(num_layers=24, hidden_size=2560)
    spec = inspect_hf_config(cfg)
    parity = _make_parity(spec)

    turing = DeviceDescriptor(
        device_index=0,
        backend="cuda",
        device_name="NVIDIA GeForce RTX 2070",
        device_uuid="GPU-turing-0",
        arch_tag="sm_75",
        mem_total_mb=8192,
        mem_free_mb=7600,
        supports_bf16=False,
        supports_fp8=False,
        supports_nf4=True,
        mem_ceiling_ratio=0.88,
    )
    ampere = DeviceDescriptor(
        device_index=0,
        backend="cuda",
        device_name="NVIDIA GeForce RTX 3060",
        device_uuid="GPU-ampere-0",
        arch_tag="sm_86",
        mem_total_mb=12288,
        mem_free_mb=11500,
        supports_bf16=True,
        supports_fp8=False,
        supports_nf4=True,
        mem_ceiling_ratio=0.90,
    )
    nodes = [
        _make_node("coord-turing", [turing], role="coordinator", ip="192.168.1.20"),
        _make_node("worker-ampere", [ampere], role="worker", ip="192.168.1.21"),
    ]
    report = calibrate_cluster(
        spec,
        nodes,
        parity=parity,
        requested_parallelism="pipeline_1f1b",
        prefer_qlora=True,
        max_seq_len=1024,
        global_batch_size=16,
    )
    assert report.plan.compute_dtype == "fp16"
    assert report.plan.quantization_mode == "nf4"
    assert report.plan.parallelism_mode == "pipeline_1f1b"
    assert report.plan.device_assignments[1].num_layers > report.plan.device_assignments[0].num_layers


def test_calibrator_apple_mps_plus_cuda_and_unified_ceiling() -> None:
    cfg = _large_synthetic_llama_config(num_layers=16, hidden_size=2048)
    spec = inspect_hf_config(cfg)
    parity = _make_parity(spec)

    mps = DeviceDescriptor(
        device_index=0,
        backend="mps",
        device_name="Apple M3 Max",
        device_uuid="MPS-apple-0",
        arch_tag="apple_m3",
        mem_total_mb=32768,
        mem_free_mb=28000,
        supports_bf16=True,
        supports_fp8=False,
        supports_nf4=False,
        mem_ceiling_ratio=0.75,
    )
    cuda = DeviceDescriptor(
        device_index=0,
        backend="cuda",
        device_name="NVIDIA GeForce RTX 4090",
        device_uuid="GPU-ada-0",
        arch_tag="sm_89",
        mem_total_mb=24576,
        mem_free_mb=23000,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        mem_ceiling_ratio=0.90,
    )
    nodes = [
        _make_node("coord-cuda", [cuda], role="coordinator", os_family="linux", ip="192.168.1.30"),
        _make_node("worker-mac", [mps], role="worker", os_family="macos", ip="192.168.1.31", link_class="wifi", link_speed_mbps=300.0),
    ]
    report = calibrate_cluster(
        spec,
        nodes,
        parity=parity,
        requested_parallelism="auto",
        prefer_qlora=True,
        max_seq_len=1024,
        goodput_mbps=220.0,
        rtt_ms=14.0,
        link_class="wifi",
    )
    # MPS lacks NF4 so cluster auto-negotiates LoRA (quantization_mode="none") + int8_zstd over Wi-Fi!
    assert report.plan.quantization_mode == "none"
    assert report.plan.parallelism_mode == "weighted_diloco"
    assert report.plan.transport.coll_codec == "int8_zstd"
    # Verify MPS unified ceiling (<= 0.75 * 28000 = 21000 MB) respected
    mac_assign = [a for a in report.plan.device_assignments if a.backend == "mps"][0]
    assert mac_assign.vram_budget_mb <= int(28000 * 0.75)


def test_calibrator_single_pc_multi_gpu_and_asymmetric_8gb_24gb() -> None:
    cfg = _large_synthetic_llama_config(num_layers=32, hidden_size=3072)
    spec = inspect_hf_config(cfg)
    parity = _make_parity(spec)

    # Case A: 1-PC 2-GPU workstation (single NodeCapability with 2 devices!)
    gpu0 = DeviceDescriptor(
        device_index=0,
        backend="cuda",
        device_name="RTX 4070",
        device_uuid="GPU-0",
        arch_tag="sm_89",
        mem_total_mb=12288,
        mem_free_mb=11500,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        mem_ceiling_ratio=0.90,
    )
    gpu1 = DeviceDescriptor(
        device_index=1,
        backend="cuda",
        device_name="RTX 4070",
        device_uuid="GPU-1",
        arch_tag="sm_89",
        mem_total_mb=12288,
        mem_free_mb=11500,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        mem_ceiling_ratio=0.90,
    )
    single_pc = [_make_node("workstation-0", [gpu0, gpu1], role="coordinator", ip="127.0.0.1")]
    rep_2gpu = calibrate_cluster(
        spec,
        single_pc,
        parity=parity,
        requested_parallelism="pipeline_1f1b",
        prefer_qlora=False,
        max_seq_len=1024,
        global_batch_size=16,
    )
    assert rep_2gpu.plan.parallelism_mode == "pipeline_1f1b"
    assert len(rep_2gpu.plan.device_assignments) == 2
    assert rep_2gpu.plan.device_assignments[0].device_index == 0
    assert rep_2gpu.plan.device_assignments[1].device_index == 1

    # Case B: Severely asymmetric 8GB + 24GB
    small_8g = DeviceDescriptor(
        device_index=0,
        backend="cuda",
        device_name="RTX 4060 8GB",
        device_uuid="GPU-8g",
        arch_tag="sm_89",
        mem_total_mb=8192,
        mem_free_mb=7400,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        mem_ceiling_ratio=0.88,
    )
    big_24g = DeviceDescriptor(
        device_index=0,
        backend="cuda",
        device_name="RTX 4090 24GB",
        device_uuid="GPU-24g",
        arch_tag="sm_89",
        mem_total_mb=24576,
        mem_free_mb=23200,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        mem_ceiling_ratio=0.90,
    )
    asym_nodes = [
        _make_node("node-8g", [small_8g], role="coordinator", ip="192.168.5.10"),
        _make_node("node-24g", [big_24g], role="worker", ip="192.168.5.11"),
    ]
    rep_asym = calibrate_cluster(
        spec,
        asym_nodes,
        parity=parity,
        requested_parallelism="pipeline_1f1b",
        prefer_qlora=False,
        max_seq_len=1024,
        global_batch_size=16,
    )
    a0, a1 = rep_asym.plan.device_assignments
    assert a0.num_layers < a1.num_layers
    assert a0.layer_start == 0 and a0.layer_end == a1.layer_start and a1.layer_end == 32
    # All stage estimates strictly within each device's usable VRAM budget
    for detail in rep_asym.stage_details:
        assert detail.estimated_mem_mb <= detail.usable_mem_mb


def test_calibrator_grpo_kv_cache_budget_and_pass3_retry() -> None:
    cfg = _large_synthetic_llama_config(num_layers=16, hidden_size=2048)
    spec = inspect_hf_config(cfg)
    parity = _make_parity(spec)

    kv_small = compute_stage_kv_cache_mb(
        spec,
        num_layers_on_stage=8,
        compute_dtype="bf16",
        max_seq_len=1024,
        grpo_decode_microbatch=2,
        grpo_max_gen_tokens=256,
    )
    kv_large = compute_stage_kv_cache_mb(
        spec,
        num_layers_on_stage=8,
        compute_dtype="bf16",
        max_seq_len=1024,
        grpo_decode_microbatch=4,
        grpo_max_gen_tokens=1024,
    )
    assert kv_small > 0
    assert kv_large > kv_small * 2

    dev0 = DeviceDescriptor(
        device_index=0,
        backend="cuda",
        device_name="GPU-A",
        device_uuid="GPU-A",
        arch_tag="sm_89",
        mem_total_mb=16384,
        mem_free_mb=15000,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        mem_ceiling_ratio=0.90,
    )
    dev1 = DeviceDescriptor(
        device_index=0,
        backend="cuda",
        device_name="GPU-B",
        device_uuid="GPU-B",
        arch_tag="sm_89",
        mem_total_mb=16384,
        mem_free_mb=15000,
        supports_bf16=True,
        supports_fp8=True,
        supports_nf4=True,
        mem_ceiling_ratio=0.90,
    )
    nodes = [
        _make_node("coord", [dev0], role="coordinator", ip="192.168.2.10"),
        _make_node("worker", [dev1], role="worker", ip="192.168.2.11"),
    ]

    # Inject a simulated Pass 3 OOM on attempt 0 -> verifies closed-loop Pass 3 step-down retry!
    attempts = {"count": 0}

    def _pass3_fail_once(plan) -> tuple[bool, str]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return False, "simulated pass3 oom"
        return True, "ok"

    report = calibrate_cluster(
        spec,
        nodes,
        parity=parity,
        workload="grpo",
        requested_parallelism="pipeline_1f1b",
        prefer_qlora=True,
        max_seq_len=1024,
        grpo_decode_microbatch=2,
        grpo_max_gen_tokens=512,
        pass3_hook=_pass3_fail_once,
    )
    assert report.pass3_verified is True
    assert report.pass3_retries == 1
    assert all(a.kv_cache_budget_mb > 0 for a in report.plan.device_assignments)


def test_live_pass1_and_pass3_calibration_on_cpu_backend() -> None:
    cfg = _tiny_llama_config(num_layers=4)
    spec = inspect_hf_config(cfg)
    parity = _make_parity(spec)
    cpu_backend = CpuBackend()
    cpu_desc = cpu_backend.get_device_descriptor(0)

    slot = DeviceSlot(node_id="local-cpu", role="coordinator", descriptor=cpu_desc)
    prof = run_pass1_two_layer_probe(
        spec,
        slot,
        cpu_backend,
        compute_dtype="fp32",
        quantization_mode="none",
        lora_config=LoraConfigSpec(r=4, alpha=8, target_modules=["q_proj", "v_proj"]),
        probe_seq_len=32,
    )
    assert prof.empirical is True
    assert prof.measured_tps > 0.0
    assert prof.layer_ms_ckpt >= prof.layer_ms_no_ckpt

    node = _make_node("local-cpu", [cpu_desc], role="coordinator", ip="127.0.0.1")
    report = calibrate_cluster(
        spec,
        [node],
        parity=parity,
        workload="grpo",
        requested_parallelism="solo",
        max_seq_len=64,
        global_batch_size=4,
        lora_config=LoraConfigSpec(r=4, alpha=8, target_modules=["q_proj", "v_proj"]),
        local_backend=cpu_backend,
        run_live_pass1=True,
        run_live_pass3=True,
    )
    assert report.pass3_verified is True
    assert report.plan.device_assignments[0].kv_cache_budget_mb > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live GPU Pass 1+3 calibration")
def test_live_pass1_and_pass3_calibration_on_cuda_backend() -> None:
    cfg = _tiny_llama_config(num_layers=4)
    spec = inspect_hf_config(cfg)
    parity = _make_parity(spec)
    cuda_backend = CudaBackend()
    cuda_desc = cuda_backend.get_device_descriptor(0)

    node = _make_node("local-cuda", [cuda_desc], role="coordinator", ip="127.0.0.1")
    report = calibrate_cluster(
        spec,
        [node],
        parity=parity,
        workload="sft",
        requested_parallelism="solo",
        max_seq_len=64,
        global_batch_size=4,
        lora_config=LoraConfigSpec(r=4, alpha=8, target_modules=["q_proj", "v_proj"]),
        local_backend=cuda_backend,
        run_live_pass1=True,
        run_live_pass3=True,
    )
    assert report.pass3_verified is True
    assert report.probe_profiles[0].empirical is True
    assert report.probe_profiles[0].measured_tps > 0.0


def test_oom_recovery_controller_step_down_and_25_step_up() -> None:
    ctrl = OomRecoveryController(
        global_batch_size=32,
        micro_batch_size=4,
        num_microbatches=8,
        grad_accum_steps=1,
        grad_checkpointing=False,
        max_seq_len=2048,
        num_stages=2,
        parallelism_mode="pipeline_1f1b",
        step_up_interval=25,
    )

    # OOM #1: enables grad_checkpointing first, preserves global_batch_size=32
    d1 = ctrl.on_oom(step=1)
    assert d1.action == "step_down"
    assert d1.grad_checkpointing is True
    assert d1.micro_batch_size == 4
    assert d1.global_batch_size == 32

    # OOM #2: halves micro_batch_size (4 -> 2) and doubles num_microbatches (8 -> 16), global_batch=32!
    d2 = ctrl.on_oom(step=2)
    assert d2.action == "step_down"
    assert d2.micro_batch_size == 2
    assert d2.num_microbatches == 16
    assert d2.micro_batch_size * d2.num_microbatches == 32

    # 24 clean steps -> no step-up yet
    for s in range(3, 27):
        res = ctrl.on_step_success(s, peak_mem_ratio=0.60)
        assert res.action == "none"

    # 25th consecutive clean step -> steps micro_batch_size back up (2 -> 4, M: 16 -> 8)!
    d_up = ctrl.on_step_success(27, peak_mem_ratio=0.60)
    assert d_up.action == "step_up"
    assert d_up.micro_batch_size == 4
    assert d_up.num_microbatches == 8
    assert d_up.global_batch_size == 32

    # If OOM immediately follows step-up, anti-thrash doubles step_up_interval (25 -> 50)
    ctrl.on_oom(step=28)
    assert ctrl.step_up_interval == 50

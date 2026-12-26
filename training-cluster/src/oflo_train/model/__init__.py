"""Model introspection, selective HF stage loading, and 3-pass empirical calibration."""

from oflo_train.model.calibrator import (
    CalibrationReport,
    DeviceProbeProfile,
    OomRecoveryController,
    OomRecoveryDecision,
    StageCalibrationDetail,
    calibrate_cluster,
    compute_stage_kv_cache_mb,
    estimate_probe_from_device_spec,
    run_pass1_two_layer_probe,
    run_pass3_verification_dry_run,
    solve_1f1b_partition_dp,
)
from oflo_train.model.introspect import (
    LayerCallSpec,
    ModelArchitectureSpec,
    compute_model_parity_digest,
    inspect_hf_config,
    inspect_hf_model,
)
from oflo_train.model.stage_loader import (
    PipelineStageModule,
    StageForwardOutput,
    StageLocalDynamicCache,
    build_peft_lora_config,
    chunked_causal_lm_loss,
    chunked_linear_cross_entropy,
    chunked_token_logprobs,
    load_pipeline_stage,
)

__all__ = [
    "LayerCallSpec",
    "ModelArchitectureSpec",
    "inspect_hf_config",
    "inspect_hf_model",
    "compute_model_parity_digest",
    "StageLocalDynamicCache",
    "StageForwardOutput",
    "PipelineStageModule",
    "build_peft_lora_config",
    "chunked_linear_cross_entropy",
    "chunked_causal_lm_loss",
    "chunked_token_logprobs",
    "load_pipeline_stage",
    "DeviceProbeProfile",
    "StageCalibrationDetail",
    "CalibrationReport",
    "OomRecoveryDecision",
    "OomRecoveryController",
    "compute_stage_kv_cache_mb",
    "estimate_probe_from_device_spec",
    "run_pass1_two_layer_probe",
    "solve_1f1b_partition_dp",
    "run_pass3_verification_dry_run",
    "calibrate_cluster",
]

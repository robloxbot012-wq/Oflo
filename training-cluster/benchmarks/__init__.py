"""First-principles distributed scaling & maximum-device-count roofline benchmarks for oflo-train."""

from benchmarks.cluster_scaling_analyzer import (
    DEFAULT_N_GRID,
    GPU_SPECS,
    MODEL_PROFILES,
    NETWORK_PROFILES,
    ArchitecturalLeverImpact,
    CalibrationAnchors,
    ClusterScalingAnalyzer,
    GpuSpec,
    ModelProfile,
    NetworkProfile,
    ScalingCeilingSummary,
    ScalingPoint,
    calibrate_from_live_proof,
    compute_wifi_csma_efficiency,
    generate_full_scaling_report,
    pipeline_bubble_fraction,
)

__all__ = [
    "DEFAULT_N_GRID",
    "GPU_SPECS",
    "MODEL_PROFILES",
    "NETWORK_PROFILES",
    "ArchitecturalLeverImpact",
    "CalibrationAnchors",
    "ClusterScalingAnalyzer",
    "GpuSpec",
    "ModelProfile",
    "NetworkProfile",
    "ScalingCeilingSummary",
    "ScalingPoint",
    "calibrate_from_live_proof",
    "compute_wifi_csma_efficiency",
    "generate_full_scaling_report",
    "pipeline_bubble_fraction",
]

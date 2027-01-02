//! `oflo-engine`: Clean-slate Rust + native Blackwell CUDA inference engine for Oflo v8.
//!
//! Zero `llama.cpp`, `ggml`, `cudart`, or `cublas` dependencies. Provides:
//! - Unified static-graph execution plans ([`graph_compile`]) across `qwen4exp`, `qwen3`,
//!   `llama`, `deepseek` (MLA+CSA2+Engram), and `glm_mixtral` ([`arch`]).
//! - TTFT-priority chunked prefill & continuous batching ([`scheduler`]).
//! - Lossless full-vocabulary sampling & exact `f64` residual rejection ([`sampler`]),
//!   adaptive MTP (`blk.40`, [`spec_mtp`]), zero-VRAM N-gram drafting ([`spec_ngram`]),
//!   and in-process `VerifyBackend` adaptation ([`verify_adapter`]).
//! - Zero-alloc OpenAI + Ollama + Prometheus HTTP server ([`http_server`]).
//! - Multi-shard GGUF discovery including Ollama `sha256-*` blob sets ([`startup`]).

pub mod arch;
pub mod contract;
pub mod dsv41_gpu_trunk;
pub mod expert_io;
pub mod forward;
pub mod gpu_moe_pool;
pub mod graph_compile;
pub mod http_server;
pub mod hw_profile;
pub mod parity_tap;
pub mod reasoning;
pub mod remote_moe;
pub mod runtime_cpu_typed;
pub mod runtime_mla_gpu;
pub mod runtime_std_gpu;
pub mod sampler;
pub mod scheduler;
pub mod spec_mtp;
pub mod spec_ngram;
pub mod stage_dispatch;
pub mod startup;
pub mod verify_adapter;

pub use contract::{
    ContractValidationInput, ContractValidator, ModelContractError, TensorId,
    ValidatedModelContract,
};
pub use expert_io::{
    build_expert_slice_span, AsyncExpertIoEngine, BackgroundRepackQueue, ExpertIoBackendKind,
    ExpertIoConfig, ExpertIoTelemetry, ExpertIoTelemetrySnapshot, ExpertSlabBufferPool,
    ExpertSliceSpan, LoadedExpertRaw, PrefetchReadyCallback, RepackJob, RepackUpgradeCallback,
    RepackedExpertReady,
};
pub use gpu_moe_pool::{GpuMoeExpertPool, GpuMoeSliceLoader, GpuWeightSlice, MoeSliceKey};
pub use parity_tap::{ParityStage, ParityTapEvent, ParityTapSink, RecordingParityTapSink};
pub use remote_moe::RemoteMoePool;
pub use runtime_cpu_typed::{
    embed_tokens_typed, forward_contract_layer_range, forward_token_typed, lm_head_typed,
    CpuTypedScratch, CpuTypedState, CpuTypedWeightReader,
};
pub use runtime_mla_gpu::MlaGpuRuntime;
pub use runtime_std_gpu::StandardGpuRuntime;
pub use stage_dispatch::{forward_layer_range, ActiveStageRuntime, StageDispatchBackend};

pub use forward::{
    compare_logits_parity, dequant_row_f32, ggml_type_to_quant, CudaGpuRuntime,
    CudaKvDeviceBackend, EngineStageRpcExecutor, GgufCpuHybridBackend, GgufWeightStore,
    LayerComputeBackend, MatrixBytesEntry, OfloEngine, ReferenceCpuBackend,
};
pub use graph_compile::{
    compile_execution_plan, summarize_plan, CompiledExecutionPlan, CompiledMemoryPlan,
    HardwareBudgetSpec, RemoteStagePeer, StagePlacement,
};
pub use http_server::{
    build_http_router, ChatMessage, EngineTelemetry, GenerationEvent, GenerationRequest,
    HttpEngineBackend, HttpServerState, StructuredApiError,
};
pub use sampler::{
    compute_target_probs_into, greedy_argmax, sample_token_with_scratch, verify_speculative_chunk,
    ActiveSamplerState, ChunkVerifyOutcome, DraftTokenDist, SamplerConfig, SamplerScratch,
};
pub use scheduler::{
    ContinuousBatchScheduler, DecodeWorkItem, PrefillWorkItem, ScheduledStepBatch, SchedulerConfig,
    SequenceSlot, SlotPhase,
};
pub use spec_mtp::{
    AdaptiveMtpController, MtpConfig, MtpDraftChain, SpecDecodeMetrics, SpecDecodeSnapshot,
};
pub use spec_ngram::{NgramConfig, NgramDrafter, NgramProposal};
pub use startup::{
    discover_and_parse_gguf, DiscoveredGgufModel, DiscoveredShard, GgufTensorMeta, LoadPhase,
    StartupProgress,
};
pub use verify_adapter::{
    compute_tokenizer_sha256, EngineVerifyTarget, InProcessSpecVerifyRequest,
    InProcessVerifyAdapter, InProcessVerifyVerdict, VerifyPrefillOutput,
    VerifyTokenizerFingerprint,
};

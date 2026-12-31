"""Pluggable open-source TrainerBackend registry for Oflo containerized training."""
from __future__ import annotations

from oflo_train.trainer_backends.base import (
    BackendUnsupportedError,
    TrainerBackend,
    TrainerBackendCapabilities,
    TrainerRoundConfig,
    TrainerRoundResult,
    get_trainer_backend,
    list_trainer_backends,
    register_trainer_backend,
)
from oflo_train.trainer_backends.external_cli import (
    AxolotlBackend,
    ExternalCliTrainerBackend,
    LlamaFactoryBackend,
    TorchTuneBackend,
    run_external_cli_with_diloco_engine,
    sync_external_cli_diloco_round,
)
from oflo_train.trainer_backends.native import (
    NativeTrainerBackend,
    extract_peft_state_dict,
    load_peft_state_dict,
)
from oflo_train.trainer_backends.trl_adapter import TrlTrainerBackend
from oflo_train.trainer_backends.unsloth_adapter import UnslothTrainerBackend

register_trainer_backend("native", NativeTrainerBackend)
register_trainer_backend("trl", TrlTrainerBackend)
register_trainer_backend("unsloth", UnslothTrainerBackend)
register_trainer_backend("llama_factory", LlamaFactoryBackend)
register_trainer_backend("axolotl", AxolotlBackend)
register_trainer_backend("torchtune", TorchTuneBackend)

__all__ = [
    "BackendUnsupportedError",
    "TrainerBackend",
    "TrainerBackendCapabilities",
    "TrainerRoundConfig",
    "TrainerRoundResult",
    "NativeTrainerBackend",
    "TrlTrainerBackend",
    "UnslothTrainerBackend",
    "ExternalCliTrainerBackend",
    "LlamaFactoryBackend",
    "AxolotlBackend",
    "TorchTuneBackend",
    "extract_peft_state_dict",
    "load_peft_state_dict",
    "run_external_cli_with_diloco_engine",
    "sync_external_cli_diloco_round",
    "register_trainer_backend",
    "get_trainer_backend",
    "list_trainer_backends",
]

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

HostKind = Literal["antigravity", "cursor", "claude", "codex"]
HOST_KINDS: tuple[HostKind, ...] = ("antigravity", "cursor", "claude", "codex")
EventKind = Literal[
    "session_start",
    "turn_start",
    "file_edit",
    "tool_guard",
    "tool_observe",
    "noop",
]
DecisionKind = Literal["noop", "inject_seed", "inject_delta", "deny"]
EligibilityStatus = Literal[
    "eligible",
    "ineligible_disabled",
    "ineligible_denylist",
    "ineligible_no_markers",
    "ineligible_opt_out",
    "ineligible_oversized",
]


def parse_host(raw: str | None) -> HostKind:
    """Map a --host value to a HostKind; anything unknown stays on the Antigravity default."""
    val = (raw or "").strip().lower()
    for host in HOST_KINDS:
        if val == host:
            return host
    return "antigravity"


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max((len(text) + 3) // 4, int(len(text.split()) * 1.35))


DEFAULT_MAX_AUTO_CODE_FILES: int = 10000
DEFAULT_FREE_UNTARGETED_READS: int = 0


@dataclass(frozen=True, slots=True)
class AutoConfig:
    enabled: bool = True
    max_auto_code_files: int = DEFAULT_MAX_AUTO_CODE_FILES
    session_wait_ms: int = 2500
    turn_wait_ms: int = 600
    seed_token_budget: int = 1400
    seed_token_hard_cap: int = 1500
    delta_token_budget: int = 300
    ring_capacity: int = 32
    disabled_roots: tuple[str, ...] = ()
    allow_roots: tuple[str, ...] = ()
    cursor_prompt_context_injection: bool = False
    enforce_graph_first_guard: bool = True
    free_untargeted_reads_per_turn: int = DEFAULT_FREE_UNTARGETED_READS


@dataclass(frozen=True, slots=True)
class NormalizedHookEvent:
    host: HostKind
    kind: EventKind
    raw_event: str
    conversation_id: str
    workspace_root: str | None
    cwd: str | None
    invocation_num: int = 0
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    edited_paths: tuple[str, ...] = ()
    tool_error: str = ""
    raw_prompt: str = ""


@dataclass(frozen=True, slots=True)
class HookDecision:
    kind: DecisionKind
    text: str = ""
    revision: int = 0
    reason: str = ""


@dataclass(frozen=True, slots=True)
class GuardVerdict:
    status: EligibilityStatus
    repo_root: str | None = None
    project_id: str = ""
    reason: str = ""

    @property
    def eligible(self) -> bool:
        return self.status == "eligible" and bool(self.repo_root)


@dataclass(frozen=True, slots=True)
class DirtyResult:
    dirty: bool
    reason: str
    changed_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SessionCursor:
    schema_version: int
    host: HostKind
    conversation_id: str
    project_id: str
    repo_root: str
    epoch_id: str = ""
    seed_injected: bool = False
    last_seen_revision: int = 0
    last_structural_hash: str = ""
    turn_full_code_reads: int = 0
    turn_graph_queried: bool = False
    last_denied_key: str = ""
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "host": self.host,
            "conversation_id": self.conversation_id,
            "project_id": self.project_id,
            "repo_root": self.repo_root,
            "epoch_id": self.epoch_id,
            "seed_injected": self.seed_injected,
            "last_seen_revision": self.last_seen_revision,
            "last_structural_hash": self.last_structural_hash,
            "turn_full_code_reads": self.turn_full_code_reads,
            "turn_graph_queried": self.turn_graph_queried,
            "last_denied_key": self.last_denied_key,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionCursor:
        return cls(
            schema_version=int(data.get("schema_version") or 1),
            host=parse_host(str(data.get("host") or "antigravity")),
            conversation_id=str(data.get("conversation_id") or "default"),
            project_id=str(data.get("project_id") or ""),
            repo_root=str(data.get("repo_root") or ""),
            epoch_id=str(data.get("epoch_id") or ""),
            seed_injected=bool(data.get("seed_injected", False)),
            last_seen_revision=int(data.get("last_seen_revision") or 0),
            last_structural_hash=str(data.get("last_structural_hash") or ""),
            turn_full_code_reads=int(data.get("turn_full_code_reads") or 0),
            turn_graph_queried=bool(data.get("turn_graph_queried", False)),
            last_denied_key=str(data.get("last_denied_key") or ""),
            updated_at=float(data.get("updated_at") or 0.0),
        )

"""Per-language extractors, incrementally migrated out of graphify/extract.py.

Dispatch still flows through graphify.extract (the facade re-exports every
moved name), so importing from graphify.extract keeps working unchanged.
LANGUAGE_EXTRACTORS is a lazy Mapping resolved on first lookup via
importlib.import_module so importing graphify.extractors (or any submodule
such as graphify.extractors.base) never eagerly loads all language modules.
See MIGRATION.md for how to port another language.
"""
from __future__ import annotations

import importlib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Callable

_EXTRACTOR_SPECS: dict[str, tuple[str, str]] = {
    "apex": ("graphify.extractors.apex", "extract_apex"),
    "bash": ("graphify.extractors.bash", "extract_bash"),
    "blade": ("graphify.extractors.blade", "extract_blade"),
    "cobol": ("graphify.extractors.cobol", "extract_cobol"),
    "liquid": ("graphify.extractors.liquid", "extract_liquid"),
    "shopify_theme_json": ("graphify.extractors.shopify_theme_json", "extract_shopify_theme_json"),
    "commonlisp": ("graphify.extractors.commonlisp", "extract_commonlisp"),
    "dart": ("graphify.extractors.dart", "extract_dart"),
    "delphi_form": ("graphify.extractors.pascal_forms", "extract_delphi_form"),
    "dm": ("graphify.extractors.dm", "extract_dm"),
    "dmf": ("graphify.extractors.dm", "extract_dmf"),
    "dmi": ("graphify.extractors.dm", "extract_dmi"),
    "dmm": ("graphify.extractors.dm", "extract_dmm"),
    "elixir": ("graphify.extractors.elixir", "extract_elixir"),
    "erlang": ("graphify.extractors.erlang", "extract_erlang"),
    "fortran": ("graphify.extractors.fortran", "extract_fortran"),
    "go": ("graphify.extractors.go", "extract_go"),
    "json": ("graphify.extractors.json_config", "extract_json"),
    "julia": ("graphify.extractors.julia", "extract_julia"),
    "lazarus_form": ("graphify.extractors.pascal_forms", "extract_lazarus_form"),
    "markdown": ("graphify.extractors.markdown", "extract_markdown"),
    "objc": ("graphify.extractors.objc", "extract_objc"),
    "pascal": ("graphify.extractors.pascal", "extract_pascal"),
    "powershell": ("graphify.extractors.powershell", "extract_powershell"),
    "powershell_manifest": ("graphify.extractors.powershell", "extract_powershell_manifest"),
    "r": ("graphify.extractors.r", "extract_r"),
    "razor": ("graphify.extractors.razor", "extract_razor"),
    "rust": ("graphify.extractors.rust", "extract_rust"),
    "sln": ("graphify.extractors.sln", "extract_sln"),
    "solidity": ("graphify.extractors.solidity", "extract_solidity"),
    "sql": ("graphify.extractors.sql", "extract_sql"),
    "terraform": ("graphify.extractors.terraform", "extract_terraform"),
    "verilog": ("graphify.extractors.verilog", "extract_verilog"),
    "vbnet": ("graphify.extractors.vbnet", "extract_vbnet"),
    "zig": ("graphify.extractors.zig", "extract_zig"),
}

_ATTR_SPECS: dict[str, tuple[str, str]] = {
    attr: (mod_path, attr) for mod_path, attr in _EXTRACTOR_SPECS.values()
}


class _LazyExtractorRegistry(Mapping[str, Callable[[Path], dict]]):
    """Lazy Mapping resolving each language's extractor on first access and caching it."""

    __slots__ = ("_specs", "_cache")

    def __init__(self, specs: dict[str, tuple[str, str]]) -> None:
        self._specs = specs
        self._cache: dict[str, Callable[[Path], dict]] = {}

    def __getitem__(self, key: str) -> Callable[[Path], dict]:
        fn = self._cache.get(key)
        if fn is None:
            mod_path, attr = self._specs[key]
            fn = getattr(importlib.import_module(mod_path), attr)
            self._cache[key] = fn
        return fn

    def __contains__(self, key: object) -> bool:
        return key in self._specs

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def __repr__(self) -> str:
        return f"_LazyExtractorRegistry({list(self._specs)!r})"


LANGUAGE_EXTRACTORS: Mapping[str, Callable[[Path], dict]] = _LazyExtractorRegistry(
    _EXTRACTOR_SPECS
)


def __getattr__(name: str):
    spec = _ATTR_SPECS.get(name)
    if spec is not None:
        mod_path, attr = spec
        obj = getattr(importlib.import_module(mod_path), attr)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_ATTR_SPECS))

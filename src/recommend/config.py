"""Config dataclasses from YAML files plus `key=value` overrides from the command line."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import yaml

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

Config = TypeVar("Config", bound="DataclassInstance")


def load_yaml(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Read a YAML mapping and apply `key=value` overrides, each value parsed as YAML."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        raw[key.strip()] = yaml.safe_load(value)
    return raw


def from_mapping(cls: type[Config], raw: dict[str, Any]) -> Config:
    """Build a config dataclass; an unknown key is an error, not a silently ignored typo."""
    unknown = sorted(set(raw) - {f.name for f in fields(cls)})
    if unknown:
        raise ValueError(f"unknown config key(s): {unknown}")
    return cls(**raw)


def load_config(cls: type[Config], path: str | Path, overrides: list[str] | None = None) -> Config:
    """Build a config dataclass from a YAML file plus `key=value` overrides."""
    return from_mapping(cls, load_yaml(path, overrides))

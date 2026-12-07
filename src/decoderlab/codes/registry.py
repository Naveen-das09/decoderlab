"""Unified code registry and preset catalog for Surface, HGP, and BB qLDPC codes."""

from __future__ import annotations

from typing import Any

from decoderlab.codes.base import CodeAlgebraError, CodeFamily, CodeInstance
from decoderlab.codes.bb import BB_PRESETS, BivariateBicycleCode
from decoderlab.codes.hgp import HGP_PRESETS, HypergraphProductCode
from decoderlab.codes.surface import RotatedSurfaceCode
from decoderlab.schemas import CodeConfig

_FAMILIES: dict[str, CodeFamily] = {
    "surface": RotatedSurfaceCode(),
    "hgp": HypergraphProductCode(),
    "bb": BivariateBicycleCode(),
}

_PRESET_SHORTCUTS: dict[str, CodeConfig] = {
    "surface_d3": CodeConfig(family="surface", distance=3),
    "surface_d5": CodeConfig(family="surface", distance=5),
    "surface_d7": CodeConfig(family="surface", distance=7),
    "surface_d9": CodeConfig(family="surface", distance=9),
    "surface_d11": CodeConfig(family="surface", distance=11),
    "hgp25": CodeConfig(family="hgp", preset="hgp25"),
    "hgp58": CodeConfig(family="hgp", preset="hgp58"),
    "bb18": CodeConfig(family="bb", preset="bb18"),
    "bb72": CodeConfig(family="bb", preset="bb72"),
}


def resolve_preset_config(preset_name: str) -> CodeConfig:
    """Resolve a human-friendly preset key (e.g. 'bb72', 'surface_d5') to a CodeConfig."""
    key = preset_name.lower().strip()
    if key not in _PRESET_SHORTCUTS:
        raise CodeAlgebraError(
            f"Unknown code preset '{preset_name}'. Available: {sorted(_PRESET_SHORTCUTS)}"
        )
    return _PRESET_SHORTCUTS[key]


def build_code(config: CodeConfig) -> CodeInstance:
    """Construct and validate a CodeInstance from a CodeConfig."""
    if config.family not in _FAMILIES:
        raise CodeAlgebraError(f"Unknown code family '{config.family}'")

    family = _FAMILIES[config.family]
    kwargs: dict[str, Any] = dict(config.params)
    if config.preset is not None:
        kwargs["preset"] = config.preset
    if config.distance is not None:
        kwargs["distance"] = config.distance
    return family.build(**kwargs)


def list_code_presets() -> list[dict[str, Any]]:
    """Return metadata for all built-in verified code presets."""
    presets: list[dict[str, Any]] = []
    for d in (3, 5, 7):
        presets.append(
            {
                "id": f"surface_d{d}",
                "family": "surface",
                "label": f"Rotated Surface [[{d * d}, 1, {d}]]",
                "config": CodeConfig(family="surface", distance=d).model_dump(),
            }
        )
    for key in sorted(HGP_PRESETS):
        inst = build_code(CodeConfig(family="hgp", preset=key))
        presets.append(
            {
                "id": key,
                "family": "hgp",
                "label": f"HGP {key.upper()} [[{inst.n}, {inst.k}, {inst.d_nominal}]]",
                "config": CodeConfig(family="hgp", preset=key).model_dump(),
            }
        )
    for key in sorted(BB_PRESETS):
        inst = build_code(CodeConfig(family="bb", preset=key))
        presets.append(
            {
                "id": key,
                "family": "bb",
                "label": f"BB {key.upper()} [[{inst.n}, {inst.k}, {inst.d_nominal}]]",
                "config": CodeConfig(family="bb", preset=key).model_dump(),
            }
        )
    return presets

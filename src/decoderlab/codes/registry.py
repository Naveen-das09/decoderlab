"""Unified code registry and preset catalog for Surface, HGP, and BB qLDPC codes."""

from __future__ import annotations

from typing import Any

from decoderlab.codes.base import CodeAlgebraError, CodeFamily, CodeInstance
from decoderlab.codes.bb import BB_PRESETS, BivariateBicycleCode
from decoderlab.codes.css import CustomCSSCode
from decoderlab.codes.hgp import HGP_PRESETS, HypergraphProductCode
from decoderlab.codes.surface import RotatedSurfaceCode
from decoderlab.schemas import CodeConfig

_FAMILIES: dict[str, CodeFamily] = {
    "surface": RotatedSurfaceCode(),
    "hgp": HypergraphProductCode(),
    "bb": BivariateBicycleCode(),
    "css": CustomCSSCode(),
}


def register_code_family(name: str, family: CodeFamily) -> None:
    """Register a custom algebraic code family without modifying core DecoderLab modules."""
    _FAMILIES[name.lower().strip()] = family


def list_registered_code_families() -> list[str]:
    """Return all registered code family names."""
    return sorted(_FAMILIES)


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
    "bb144": CodeConfig(family="bb", preset="bb144"),
}


def resolve_preset_config(preset_name: str, store: Any | None = None) -> CodeConfig:
    """Resolve a preset key (e.g. 'bb72') or a persisted custom code ID to a CodeConfig."""
    key = preset_name.lower().strip()
    if key in _PRESET_SHORTCUTS:
        return _PRESET_SHORTCUTS[key]
    if store is not None:
        custom = store.get_custom_code(key)
        if custom is not None and isinstance(custom.code_config, CodeConfig):
            return custom.code_config
    raise CodeAlgebraError(
        f"Unknown code preset '{preset_name}'. Available built-ins: {sorted(_PRESET_SHORTCUTS)}"
    )


def code_config_label(cfg: CodeConfig) -> str:
    """Return canonical identifier string for any built-in or custom CodeConfig."""
    if cfg.preset:
        return cfg.preset
    custom_name = cfg.params.get("name")
    if isinstance(custom_name, str) and custom_name.strip():
        return custom_name.strip()
    if cfg.distance is not None:
        return f"{cfg.family}_d{cfg.distance}"
    return cfg.family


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

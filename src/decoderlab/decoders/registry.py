"""Decoder plugin registry mapping DecoderConfig -> Decoder backend."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from decoderlab.decoders.base import Decoder, UnsupportedDecoderError
from decoderlab.decoders.bposd import BPLSDDecoder, BPOSDDecoder
from decoderlab.decoders.mwpm import MWPMDecoder
from decoderlab.decoders.neural_onnx import ONNXNeuralDecoder
from decoderlab.schemas import DecoderConfig

DecoderFactory = Callable[[dict[str, Any]], Decoder]


def _make_mwpm(params: dict[str, Any]) -> Decoder:
    return MWPMDecoder(erasure_aware=bool(params.get("erasure_aware", False)))


def _make_bposd(params: dict[str, Any]) -> Decoder:
    return BPOSDDecoder(
        max_iter=int(params.get("max_iter", 30)),
        bp_method=str(params.get("bp_method", "ms")),
        osd_method=str(params.get("osd_method", "osd_0")),
        osd_order=int(params.get("osd_order", 0)),
        error_rate=float(params.get("error_rate", 0.02)),
    )


def _make_bplsd(params: dict[str, Any]) -> Decoder:
    return BPLSDDecoder(
        max_iter=int(params.get("max_iter", 30)),
        bp_method=str(params.get("bp_method", "ms")),
        lsd_method=str(params.get("lsd_method", "lsd_0")),
        lsd_order=int(params.get("lsd_order", params.get("osd_order", 0))),
        error_rate=float(params.get("error_rate", 0.02)),
    )


def _make_onnx_neural(params: dict[str, Any], *, use_osd: bool) -> Decoder:
    onnx_path = params.get("onnx_path")
    if not onnx_path:
        raise UnsupportedDecoderError("Neural ONNX decoder requires 'onnx_path' in params")
    return ONNXNeuralDecoder(
        onnx_path=str(onnx_path),
        use_osd=use_osd,
        enforce_syndrome=bool(params.get("enforce_syndrome", use_osd)),
        osd_order=int(params.get("osd_order", 0)),
        precision=str(params.get("precision", "fp32")),
        num_threads=int(params.get("num_threads", 1)),
    )


_REGISTRY: dict[str, DecoderFactory] = {
    "mwpm": _make_mwpm,
    "bposd": _make_bposd,
    "bplsd": _make_bplsd,
    "equivariant_mpnn": lambda p: _make_onnx_neural(p, use_osd=False),
    "equivariant_mpnn_osd": lambda p: _make_onnx_neural(p, use_osd=True),
}


def register_decoder(name: str, factory: DecoderFactory) -> None:
    """Register a custom or neural decoder factory in the global registry."""
    _REGISTRY[name.lower().strip()] = factory


def list_registered_decoders() -> list[str]:
    """Return all registered decoder backend names."""
    return sorted(_REGISTRY)


def build_decoder(config: DecoderConfig) -> Decoder:
    """Instantiate a Decoder from a DecoderConfig."""
    key = config.name.lower().strip()
    if key not in _REGISTRY:
        raise UnsupportedDecoderError(
            f"Unknown decoder '{config.name}'. Registered backends: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[key](config.params)

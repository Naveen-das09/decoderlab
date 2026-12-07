"""Pluggable classical and neural QEC decoder adapters."""

from decoderlab.decoders.base import (
    Decoder,
    DecoderCapabilities,
    DecodeResult,
    UnsupportedDecoderError,
)
from decoderlab.decoders.bposd import BPLSDDecoder, BPOSDDecoder
from decoderlab.decoders.mwpm import MWPMDecoder
from decoderlab.decoders.registry import (
    build_decoder,
    list_registered_decoders,
    register_decoder,
)

__all__ = [
    "BPLSDDecoder",
    "BPOSDDecoder",
    "DecodeResult",
    "Decoder",
    "DecoderCapabilities",
    "MWPMDecoder",
    "UnsupportedDecoderError",
    "build_decoder",
    "list_registered_decoders",
    "register_decoder",
]

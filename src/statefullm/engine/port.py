"""Inference boundary used by the API, independent of a particular model."""

from __future__ import annotations

from typing import Any, AsyncIterator, Protocol, TYPE_CHECKING, runtime_checkable

if TYPE_CHECKING:
    import torch
    from statefullm.core import StateManifold, TelemetryFrame


@runtime_checkable
class InferenceEnginePort(Protocol):
    """Portable boundary for model metadata, contrast and chat streaming."""

    def model_info(self) -> dict[str, Any]: ...

    def synthesize_contrast(
        self, positive_prompt: str, negative_prompt: str, layer_idx: int
    ) -> torch.Tensor: ...

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        manifold: StateManifold,
        temperature: float,
        max_tokens: int,
        control_mode: str = "steered",
    ) -> AsyncIterator[str | TelemetryFrame]: ...

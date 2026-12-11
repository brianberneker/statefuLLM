"""Small, request-scoped hooks for transformer residual streams."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from statefullm.core import AxisVector


def transformer_layers(model: Any) -> Any:
    """Find the decoder block list on common Hugging Face model families."""
    for path in (
        "model.layers",
        "model.decoder.layers",
        "transformer.h",
        "transformer.blocks",
        "gpt_neox.layers",
        "model.transformer.blocks",
    ):
        value = model
        try:
            for name in path.split("."):
                value = getattr(value, name)
        except AttributeError:
            continue
        if len(value):
            return value
    raise ValueError("Unsupported model architecture: decoder layers not found")


def layer_at(model: Any, index: int) -> Any:
    """Resolve and validate one decoder layer."""
    layers = transformer_layers(model)
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(layers):
        raise ValueError(f"target layer {index!r} outside [0, {len(layers)})")
    return layers[index]


def _hidden(output: Any) -> Any:
    if isinstance(output, tuple):
        return output[0]
    return output


def _replace(output: Any, hidden: Any) -> Any:
    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


@contextmanager
def capture_layer(model: Any, index: int) -> Iterator[list[torch.Tensor]]:
    """Capture full activations for contrast synthesis."""
    captured = []

    def hook(_module, _inputs, output):
        captured.append(_hidden(output).detach())

    handle = layer_at(model, index).register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


class ResidualStreamHookContext:
    """Probe pre-write projections and optionally steer decoding steps.

    In angular mode the first axis coefficient is the signed angle in radians.
    Angular random-null uses the chord's norm, then applies the additive
    safety clamp, rather than performing the original planar rotation.
    """

    def __init__(
        self, model: Any, layer_idx: int, axes: Sequence[AxisVector],
        mode: str = "norm_clamp", control_mode: str = "steered", seed: str = "",
        steer_prefill: bool = False,
    ) -> None:
        if mode not in ("norm_clamp", "angular_2d", "disabled"):
            raise ValueError("unknown steering mode")
        if control_mode not in ("steered", "unsteered", "random_null"):
            raise ValueError("unknown control mode")
        if mode == "angular_2d" and len(axes) != 2:
            raise ValueError("angular_2d requires exactly two axes")
        if any(axis.layer_idx != layer_idx for axis in axes):
            raise ValueError("axis layer must match target layer")
        if mode == "angular_2d":
            from statefullm.core.math import validate_orthonormal_axes

            if not validate_orthonormal_axes(axes):
                raise ValueError("angular_2d requires orthonormal axes")
        self.model = model
        self.layer_idx = layer_idx
        self.axes = axes
        self.coordinates = tuple(axis.alpha for axis in axes)
        self.mode = mode
        self.control_mode = control_mode
        self.seed = seed
        self.steer_prefill = steer_prefill
        self.first_call = True
        self.projections = []
        self.norms = []
        self._basis = None
        self._delta = None
        self._handle = None

    def __enter__(self) -> ResidualStreamHookContext:
        if self._handle is not None:
            raise RuntimeError("hook context is already active")
        self._handle = layer_at(self.model, self.layer_idx).register_forward_hook(self)
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _prepare(self, hidden: torch.Tensor) -> None:
        import torch

        # Stack axes once on the same device as the residual stream.
        vectors = []
        for axis in self.axes:
            vector = torch.as_tensor(axis.vector, device=hidden.device, dtype=torch.float32).flatten()
            if vector.numel() != hidden.shape[-1]:
                raise ValueError("axis dimension does not match model hidden size")
            length = torch.linalg.vector_norm(vector)
            if not torch.isfinite(length) or length.item() == 0:
                raise ValueError("axis vector must be finite and nonzero")
            vectors.append(vector / length)
        self._basis = torch.stack(vectors) if vectors else torch.empty((0, hidden.shape[-1]), device=hidden.device, dtype=torch.float32)
        coefficients = torch.as_tensor(self.coordinates, device=hidden.device, dtype=torch.float32)
        self._delta = coefficients @ self._basis

    def __call__(self, _module: Any, _inputs: Any, output: Any) -> Any:
        import torch
        from statefullm.core.math import angular_rotate_2d, make_norm_matched_random_vector, norm_preserving_clamp

        hidden = _hidden(output)
        if self._basis is None:
            self._prepare(hidden)
        is_prefill = self.first_call
        self.first_call = False
        # Capture measurements before writing so feedback is not self-referential.
        last = hidden[:, -1, :].float()
        projection = last @ self._basis.T
        if not is_prefill:
            self.projections.append(projection.mean(dim=0).detach().cpu().tolist())
            self.norms.append(torch.linalg.vector_norm(last, dim=-1).mean().item())
        if (not is_prefill or self.steer_prefill) and self.mode != "disabled" and self.control_mode in ("steered", "random_null"):
            last = hidden[:, -1, :].float()
            seed = int.from_bytes(hashlib.sha256(self.seed.encode()).digest()[:8], "big") % (2**63)
            if self.mode == "norm_clamp":
                delta = self._delta.expand_as(last)
                if self.control_mode == "random_null":
                    delta = make_norm_matched_random_vector(delta, seed)
                new_last = norm_preserving_clamp(last, delta)
            elif self.mode == "angular_2d":
                new_last = angular_rotate_2d(last, self._basis[0], self._basis[1], float(self.coordinates[0]))
                if self.control_mode == "random_null":
                    delta = make_norm_matched_random_vector(new_last - last, seed)
                    new_last = norm_preserving_clamp(last, delta)
            hidden = hidden.clone()
            hidden[:, -1, :] = new_last.to(hidden.dtype)
            output = _replace(output, hidden)
        return output


def repetition_detected(text: str, n: int = 3, max_occurrences: int | None = None) -> bool:
    """Detect a word n-gram reaching the configured occurrence threshold."""
    if max_occurrences is None:
        from statefullm.core import GuardrailLimits

        max_occurrences = GuardrailLimits().max_consecutive_repetition
    if n <= 0 or max_occurrences <= 0:
        raise ValueError("n and max_occurrences must be positive")
    words = text.lower().split()
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] >= max_occurrences:
            return True
    return False


def summarize_hook(hook: ResidualStreamHookContext) -> tuple[list[float], list[float], float]:
    """Aggregate the request's compact on-device readouts."""
    if not hook.projections:
        zeros = [0.0] * len(hook.axes)
        return zeros, zeros.copy(), 0.0
    count = len(hook.projections)
    means = [sum(row[i] for row in hook.projections) / count for i in range(len(hook.projections[0]))]
    return means, hook.projections[-1], sum(hook.norms) / len(hook.norms)

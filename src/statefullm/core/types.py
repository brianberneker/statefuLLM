"""Frozen value types shared by the pure core and the imperative shell."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, TypeAlias


FloatVector: TypeAlias = tuple[float, ...]
SteeringMode: TypeAlias = Literal["norm_clamp", "angular_2d", "disabled"]
ControlMode: TypeAlias = Literal["steered", "unsteered", "random_null"]


def _finite_tuple(values: tuple[float, ...] | list[float], name: str) -> FloatVector:
    result = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain only finite values")
    return result


@dataclass(frozen=True)
class AxisVector:
    """Named, unit-direction candidate with its effective steering coefficient."""

    name: str
    layer_idx: int
    vector: FloatVector
    alpha: float = 0.0
    positive_prompt: str = ""
    negative_prompt: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("axis name must be non-empty")
        if self.layer_idx < 0:
            raise ValueError("layer_idx must be non-negative")
        vector = _finite_tuple(self.vector, "vector")
        if not vector:
            raise ValueError("axis vector must not be empty")
        object.__setattr__(self, "vector", vector)
        if not math.isfinite(self.alpha) or abs(self.alpha) > 2.0:
            raise ValueError("alpha must be finite and within [-2, 2]")


@dataclass(frozen=True)
class StateManifold:
    """Immutable model steering snapshot; state coordinates mirror axis alphas."""

    model_id: str
    target_layer: int
    axes: tuple[AxisVector, ...] = ()
    state_coords: FloatVector = ()
    mode: SteeringMode = "norm_clamp"
    turn_count: int = 0
    kv_cache_dirty: bool = False
    guardrail_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("model_id must be non-empty")
        if self.target_layer < 0 or self.turn_count < 0:
            raise ValueError("target_layer and turn_count must be non-negative")
        if self.mode not in ("norm_clamp", "angular_2d", "disabled"):
            raise ValueError("mode must be norm_clamp, angular_2d, or disabled")
        axes = tuple(self.axes)
        if any(not isinstance(axis, AxisVector) for axis in axes):
            raise TypeError("axes must contain AxisVector values")
        if axes and len({len(axis.vector) for axis in axes}) != 1:
            raise ValueError("all axes must have the same vector dimension")
        coordinates = _finite_tuple(self.state_coords, "state_coords")
        if axes and not coordinates:
            coordinates = tuple(axis.alpha for axis in axes)
        if coordinates and axes and len(coordinates) != len(axes):
            raise ValueError("state_coords must have one coordinate per axis")
        if coordinates and not axes:
            raise ValueError("state_coords require corresponding axes")
        if any(abs(value) > 2.0 for value in coordinates):
            raise ValueError("state_coords must be within [-2, 2]")
        if axes:
            axes = tuple(
                axis if axis.alpha == coordinate else AxisVector(
                    name=axis.name,
                    layer_idx=axis.layer_idx,
                    vector=axis.vector,
                    alpha=coordinate,
                    positive_prompt=axis.positive_prompt,
                    negative_prompt=axis.negative_prompt,
                )
                for axis, coordinate in zip(axes, coordinates)
            )
        flags = tuple(self.guardrail_flags)
        if any(not isinstance(flag, str) or not flag for flag in flags):
            raise ValueError("guardrail_flags must contain non-empty strings")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "state_coords", coordinates)
        object.__setattr__(self, "guardrail_flags", flags)


@dataclass(frozen=True)
class TelemetryFrame:
    """Decode-turn readouts consumed by the homeostatic reducer."""

    turn_idx: int = 0
    token_count: int = 0
    mean_projections: FloatVector = ()
    last_projections: FloatVector = ()
    residual_norm_mean: float = 0.0
    estimated_kl_nats: float | None = None
    repetition_detected: bool = False

    def __post_init__(self) -> None:
        if self.turn_idx < 0 or self.token_count < 0:
            raise ValueError("turn_idx and token_count must be non-negative")
        object.__setattr__(
            self, "mean_projections", _finite_tuple(self.mean_projections, "mean_projections")
        )
        object.__setattr__(
            self, "last_projections", _finite_tuple(self.last_projections, "last_projections")
        )
        if not math.isfinite(self.residual_norm_mean) or self.residual_norm_mean < 0:
            raise ValueError("residual_norm_mean must be finite and non-negative")
        if self.estimated_kl_nats is not None and (
            not math.isfinite(self.estimated_kl_nats) or self.estimated_kl_nats < 0
        ):
            raise ValueError("estimated_kl_nats must be finite and non-negative")


@dataclass(frozen=True)
class GuardrailLimits:
    """Trusted, conservative bounds for state and tensor transitions."""

    max_norm_ratio: float = 0.25
    max_state_coord: float = 2.0
    homeostatic_decay: float = 0.15
    somatic_gain: float = 0.10
    collinearity_threshold: float = 0.15
    kl_ceiling_nats: float = 0.10
    max_consecutive_repetition: int = 3
    dirty_cache_delta_threshold: float = 0.35

    def __post_init__(self) -> None:
        for field_name in (
            "max_norm_ratio",
            "max_state_coord",
            "homeostatic_decay",
            "somatic_gain",
            "collinearity_threshold",
            "kl_ceiling_nats",
            "dirty_cache_delta_threshold",
        ):
            value = getattr(self, field_name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field_name} must be finite and non-negative")
        if self.max_norm_ratio > 0.25:
            raise ValueError("max_norm_ratio must not exceed 0.25")
        if not 0.10 <= self.homeostatic_decay < 1:
            raise ValueError("homeostatic_decay must be at least 0.10 and below one")
        if self.somatic_gain > 0.15:
            raise ValueError("somatic_gain must not exceed 0.15")
        if self.max_state_coord > 2.0:
            raise ValueError("max_state_coord must not exceed 2.0")
        if self.collinearity_threshold < 0.15:
            raise ValueError("collinearity_threshold must be at least 0.15")
        if self.kl_ceiling_nats > 0.10:
            raise ValueError("kl_ceiling_nats must not exceed 0.10")
        if self.dirty_cache_delta_threshold > 0.35:
            raise ValueError("dirty_cache_delta_threshold must not exceed 0.35")
        if not 1 <= self.max_consecutive_repetition <= 3:
            raise ValueError("max_consecutive_repetition must be between one and three")


@dataclass(frozen=True)
class OperatorCommand:
    """External operator update, distinct from model-generated telemetry."""

    alpha_updates: tuple[tuple[str, float], ...] | None = None
    mode: SteeringMode | None = None
    reset_homeostasis: bool = False
    control_mode: ControlMode = "steered"

    def __post_init__(self) -> None:
        if self.alpha_updates is not None:
            updates = self.alpha_updates
            if isinstance(updates, dict):
                updates = tuple(updates.items())
            normalized = tuple((str(name), float(alpha)) for name, alpha in updates)
            if any(not name for name, _ in normalized):
                raise ValueError("alpha update names must be non-empty")
            if not all(math.isfinite(alpha) for _, alpha in normalized):
                raise ValueError("alpha updates must be finite")
            object.__setattr__(self, "alpha_updates", normalized)
        if self.mode is not None and self.mode not in (
            "norm_clamp",
            "angular_2d",
            "disabled",
        ):
            raise ValueError("mode must be norm_clamp, angular_2d, or disabled")
        if self.control_mode not in ("steered", "unsteered", "random_null"):
            raise ValueError("control_mode must be steered, unsteered, or random_null")

"""Functional, immutable core for residual-state steering."""

from .math import (
    angular_rotate_2d,
    compute_actadd_vector,
    gram_schmidt_insert,
    make_norm_matched_random_vector,
    norm_preserving_clamp,
    project,
    validate_orthonormal_axes,
)
from .state import apply_operator_command, step_state
from .types import (
    AxisVector,
    ControlMode,
    FloatVector,
    GuardrailLimits,
    OperatorCommand,
    StateManifold,
    SteeringMode,
    TelemetryFrame,
)

__all__ = [
    "AxisVector",
    "ControlMode",
    "FloatVector",
    "GuardrailLimits",
    "OperatorCommand",
    "StateManifold",
    "SteeringMode",
    "TelemetryFrame",
    "angular_rotate_2d",
    "apply_operator_command",
    "compute_actadd_vector",
    "gram_schmidt_insert",
    "make_norm_matched_random_vector",
    "norm_preserving_clamp",
    "project",
    "step_state",
    "validate_orthonormal_axes",
]

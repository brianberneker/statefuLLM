"""Pure reducer for operator commands and completed-turn telemetry."""

from __future__ import annotations

import math
from dataclasses import replace

from .types import (
    AxisVector,
    GuardrailLimits,
    OperatorCommand,
    StateManifold,
    TelemetryFrame,
)

_KL_FLAG = "KL_CEILING_BREACH"
_REPETITION_FLAG = "HYPERDIRECT_INHIBITION"
_CLAMP_FLAG = "HOMEOSTATIC_CLAMP"
_RESET_FLAG = "HOMEOSTATIC_RESET"


def _l2_delta(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        return math.inf
    return math.dist(left, right)


def _mirror_coordinates(
    axes: tuple[AxisVector, ...],
    coordinates: tuple[float, ...],
) -> tuple[AxisVector, ...]:
    return tuple(
        replace(axis, alpha=coordinate)
        for axis, coordinate in zip(axes, coordinates)
    )


def apply_operator_command(
    manifold: StateManifold,
    command: OperatorCommand,
    limits: GuardrailLimits = GuardrailLimits(),
) -> StateManifold:
    """Apply slider/mode/reset controls without advancing turn or homeostasis."""
    if not isinstance(manifold, StateManifold):
        raise TypeError("manifold must be StateManifold")
    if not isinstance(command, OperatorCommand):
        raise TypeError("command must be OperatorCommand")
    if not isinstance(limits, GuardrailLimits):
        raise TypeError("limits must be GuardrailLimits")

    flags = set(manifold.guardrail_flags)
    if command.reset_homeostasis:
        coordinates = tuple(0.0 for _ in manifold.axes)
        axes = _mirror_coordinates(manifold.axes, coordinates)
        flags.clear()
        flags.add(_RESET_FLAG)
        return replace(
            manifold,
            axes=axes,
            state_coords=coordinates,
            mode=command.mode if command.mode is not None else manifold.mode,
            kv_cache_dirty=True,
            guardrail_flags=tuple(sorted(flags)),
        )

    updates = dict(command.alpha_updates or ())
    names = {axis.name for axis in manifold.axes}
    unknown = set(updates) - names
    if unknown:
        raise ValueError(f"unknown axis alpha update(s): {', '.join(sorted(unknown))}")

    old_coordinates = (
        manifold.state_coords
        if manifold.state_coords
        else tuple(axis.alpha for axis in manifold.axes)
    )
    values = []
    clamped = False
    blocked = _REPETITION_FLAG in flags or _KL_FLAG in flags
    for axis, old_value in zip(manifold.axes, old_coordinates):
        requested = updates.get(axis.name, old_value)
        value = min(max(requested, -limits.max_state_coord), limits.max_state_coord)
        if value != requested:
            clamped = True
        if blocked and abs(value) > abs(old_value):
            value = old_value
        values.append(value)
    coordinates = tuple(values)
    axes = _mirror_coordinates(manifold.axes, coordinates)
    mode = command.mode if command.mode is not None else manifold.mode
    if clamped:
        flags.add(_CLAMP_FLAG)
    else:
        flags.discard(_CLAMP_FLAG)
    delta = _l2_delta(old_coordinates, coordinates)
    mode_changed = mode != manifold.mode
    dirty = (
        manifold.kv_cache_dirty
        or delta > limits.dirty_cache_delta_threshold
        or mode_changed
    )
    if delta > limits.dirty_cache_delta_threshold:
        flags.add("DIRTY_CACHE_COEFFICIENT_DELTA")
    if mode_changed:
        flags.add("DIRTY_CACHE_MODE_CHANGE")
    return replace(
        manifold,
        axes=axes,
        state_coords=coordinates,
        mode=mode,
        kv_cache_dirty=dirty,
        guardrail_flags=tuple(sorted(flags)),
    )


def step_state(
    manifold: StateManifold,
    telemetry: TelemetryFrame,
    cmd: OperatorCommand,
    limits: GuardrailLimits = GuardrailLimits(),
) -> StateManifold:
    """Advance the homeostatic state once for completed-turn telemetry."""
    if not isinstance(manifold, StateManifold):
        raise TypeError("manifold must be StateManifold")
    if not isinstance(telemetry, TelemetryFrame):
        raise TypeError("telemetry must be TelemetryFrame")
    if not isinstance(cmd, OperatorCommand):
        raise TypeError("cmd must be OperatorCommand")
    if not isinstance(limits, GuardrailLimits):
        raise TypeError("limits must be GuardrailLimits")

    commanded = apply_operator_command(manifold, cmd, limits)
    axis_count = len(commanded.axes)
    if cmd.reset_homeostasis:
        return replace(
            commanded,
            state_coords=tuple(0.0 for _ in range(axis_count)),
            axes=_mirror_coordinates(commanded.axes, tuple(0.0 for _ in range(axis_count))),
            turn_count=manifold.turn_count + 1,
            kv_cache_dirty=True,
        )

    original = (
        manifold.state_coords
        if manifold.state_coords
        else tuple(axis.alpha for axis in manifold.axes)
    )
    if len(original) != axis_count:
        raise ValueError("state_coords must have one coordinate per axis")
    commanded_coords = commanded.state_coords
    if len(commanded_coords) != axis_count:
        raise ValueError("operator update produced an invalid coordinate shape")
    projections = telemetry.mean_projections
    if not projections:
        projections = (0.0,) * axis_count
    if len(projections) != axis_count:
        raise ValueError("decode projections must match axis count")

    operator_delta = tuple(
        updated - previous
        for updated, previous in zip(commanded_coords, original)
    )
    flags = set(commanded.guardrail_flags)
    flags.discard(_CLAMP_FLAG)
    values = tuple(
        (1.0 - limits.homeostatic_decay) * previous
        + limits.somatic_gain * projection
        + delta
        for previous, projection, delta in zip(original, projections, operator_delta)
    )
    clipped = tuple(
        min(max(value, -limits.max_state_coord), limits.max_state_coord)
        for value in values
    )
    did_clamp = clipped != values
    if did_clamp:
        flags.add(_CLAMP_FLAG)

    if telemetry.repetition_detected:
        coordinates = tuple(0.0 for _ in range(axis_count))
        flags.add(_REPETITION_FLAG)
    else:
        coordinates = clipped
        flags.discard(_REPETITION_FLAG)

    kl_breach = (
        telemetry.estimated_kl_nats is not None
        and telemetry.estimated_kl_nats > limits.kl_ceiling_nats
    )
    if kl_breach:
        coordinates = tuple(value * 0.5 for value in coordinates)
        flags.add(_KL_FLAG)
    else:
        flags.discard(_KL_FLAG)

    axes = _mirror_coordinates(commanded.axes, coordinates)
    coefficient_delta = _l2_delta(original, coordinates)
    dirty = (
        commanded.kv_cache_dirty
        or telemetry.repetition_detected
        or kl_breach
        or coefficient_delta > limits.dirty_cache_delta_threshold
    )
    if coefficient_delta > limits.dirty_cache_delta_threshold:
        flags.add("DIRTY_CACHE_COEFFICIENT_DELTA")

    return replace(
        commanded,
        axes=axes,
        state_coords=coordinates,
        turn_count=manifold.turn_count + 1,
        kv_cache_dirty=dirty,
        guardrail_flags=tuple(sorted(flags)),
    )


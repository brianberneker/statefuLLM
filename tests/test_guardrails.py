import pytest

from statefullm.core import (
    AxisVector,
    GuardrailLimits,
    OperatorCommand,
    StateManifold,
    TelemetryFrame,
    apply_operator_command,
    step_state,
)


def _manifold(coords=(0.5, 0.0), alphas=None) -> StateManifold:
    if alphas is None:
        alphas = coords
    axes = (
        AxisVector("x", 4, (1.0, 0.0), alpha=alphas[0]),
        AxisVector("y", 4, (0.0, 1.0), alpha=alphas[1]),
    )
    return StateManifold("fake", 4, axes=axes, state_coords=coords)


def test_operator_command_changes_coefficients_without_advancing_or_decaying() -> None:
    state = _manifold()
    updated = apply_operator_command(
        state,
        OperatorCommand(alpha_updates=(("x", 0.75),)),
    )
    assert updated.turn_count == state.turn_count
    assert updated.state_coords == (0.75, 0.0)
    assert tuple(axis.alpha for axis in updated.axes) == updated.state_coords


def test_operator_values_are_clamped_and_reported() -> None:
    updated = apply_operator_command(
        _manifold(coords=(0.0, 0.0)),
        OperatorCommand(alpha_updates=(("x", 3.0),)),
    )
    assert updated.state_coords == (2.0, 0.0)
    assert "HOMEOSTATIC_CLAMP" in updated.guardrail_flags


def test_completed_telemetry_applies_homeostasis_and_operator_delta() -> None:
    state = _manifold()
    updated = step_state(
        state,
        TelemetryFrame(mean_projections=(0.2, -0.1)),
        OperatorCommand(alpha_updates=(("x", 0.7),)),
        GuardrailLimits(),
    )
    expected = (
        (1 - 0.15) * 0.5 + 0.10 * 0.2 + (0.7 - 0.5),
        (1 - 0.15) * 0.0 + 0.10 * -0.1,
    )
    assert updated.turn_count == 1
    assert updated.state_coords == pytest.approx(expected)
    assert tuple(axis.alpha for axis in updated.axes) == pytest.approx(expected)


def test_repetition_immediately_zeros_effective_coefficients_and_marks_dirty() -> None:
    state = _manifold()
    updated = step_state(
        state,
        TelemetryFrame(mean_projections=(0.4, 0.2), repetition_detected=True),
        OperatorCommand(),
        GuardrailLimits(),
    )
    assert updated.state_coords == (0.0, 0.0)
    assert tuple(axis.alpha for axis in updated.axes) == (0.0, 0.0)
    assert updated.kv_cache_dirty
    assert "HYPERDIRECT_INHIBITION" in updated.guardrail_flags


def test_repetition_latch_blocks_operator_reenable_until_clean_telemetry() -> None:
    inhibited = step_state(
        _manifold(),
        TelemetryFrame(repetition_detected=True),
        OperatorCommand(),
        GuardrailLimits(),
    )
    blocked = apply_operator_command(
        inhibited,
        OperatorCommand(alpha_updates=(("x", 1.0),)),
    )
    assert blocked.state_coords == (0.0, 0.0)
    cleared = step_state(
        inhibited,
        TelemetryFrame(),
        OperatorCommand(),
        GuardrailLimits(),
    )
    assert "HYPERDIRECT_INHIBITION" not in cleared.guardrail_flags


def test_kl_breach_halves_coefficients_and_marks_dirty_even_for_small_delta() -> None:
    state = _manifold(coords=(0.01, 0.0))
    updated = step_state(
        state,
        TelemetryFrame(estimated_kl_nats=0.11),
        OperatorCommand(),
        GuardrailLimits(),
    )
    # Homeostatic decay is applied, then the KL ceiling halves the result.
    assert updated.state_coords == pytest.approx((0.01 * 0.85 * 0.5, 0.0))
    assert tuple(axis.alpha for axis in updated.axes) == pytest.approx(updated.state_coords)
    assert updated.kv_cache_dirty
    assert "KL_CEILING_BREACH" in updated.guardrail_flags


def test_reset_zeros_all_coordinates_even_when_initial_coords_are_empty() -> None:
    state = StateManifold(
        "fake",
        1,
        axes=(
            AxisVector("x", 1, (1.0, 0.0), alpha=1.0),
            AxisVector("y", 1, (0.0, 1.0), alpha=-0.5),
        ),
    )
    reset = apply_operator_command(state, OperatorCommand(reset_homeostasis=True))
    assert reset.state_coords == (0.0, 0.0)
    assert tuple(axis.alpha for axis in reset.axes) == reset.state_coords
    assert reset.turn_count == state.turn_count
    assert reset.kv_cache_dirty
    assert "HOMEOSTATIC_RESET" in reset.guardrail_flags


def test_dirty_cache_uses_l2_coefficient_delta_and_mode_changes() -> None:
    state = _manifold(coords=(0.0, 0.0))
    updated = apply_operator_command(
        state,
        OperatorCommand(alpha_updates=(("x", 0.25), ("y", 0.25))),
    )
    assert updated.kv_cache_dirty
    assert "DIRTY_CACHE_COEFFICIENT_DELTA" in updated.guardrail_flags
    mode_changed = apply_operator_command(
        state,
        OperatorCommand(mode="angular_2d"),
    )
    assert mode_changed.kv_cache_dirty


def test_limits_cannot_relax_blueprint_safety_bounds() -> None:
    for kwargs in (
        {"max_norm_ratio": 0.26},
        {"max_state_coord": 2.01},
        {"homeostatic_decay": 0.09},
        {"homeostatic_decay": 1.0},
        {"somatic_gain": 0.16},
        {"collinearity_threshold": 0.14},
        {"kl_ceiling_nats": 0.11},
        {"max_consecutive_repetition": 4},
        {"dirty_cache_delta_threshold": 0.36},
    ):
        with pytest.raises(ValueError):
            GuardrailLimits(**kwargs)


def test_nonfinite_data_and_bad_coordinate_shapes_are_rejected() -> None:
    with pytest.raises(ValueError):
        AxisVector("bad", 0, (float("nan"),))
    with pytest.raises(ValueError):
        StateManifold(
            "fake",
            0,
            axes=(AxisVector("x", 0, (1.0,)),),
            state_coords=(0.0, 0.0),
        )
    with pytest.raises(ValueError):
        TelemetryFrame(mean_projections=(float("inf"),))

import math

import pytest
import torch

from statefullm.core import (
    angular_rotate_2d,
    compute_actadd_vector,
    gram_schmidt_insert,
    make_norm_matched_random_vector,
    norm_preserving_clamp,
    project,
    validate_orthonormal_axes,
)


def test_actadd_contrast_and_gram_schmidt_insert() -> None:
    positive = torch.tensor([2.0, 0.0, 0.0])
    negative = torch.tensor([0.0, 2.0, 0.0])
    candidate = compute_actadd_vector(positive, negative, 1e-8)
    assert torch.allclose(candidate, torch.tensor([2**-0.5, -(2**-0.5), 0.0]))
    basis = torch.tensor([[1.0, 0.0, 0.0]])
    expanded, residual_norm = gram_schmidt_insert(
        existing_basis=basis,
        candidate=torch.tensor([1.0, 1.0, 0.0]),
        collinearity_threshold=0.15,
        eps=1e-8,
    )
    assert residual_norm == pytest.approx(1.0)
    assert torch.allclose(expanded[1], torch.tensor([0.0, 1.0, 0.0]), atol=1e-7)
    assert validate_orthonormal_axes(tuple(expanded))

    empty_basis, empty_norm = gram_schmidt_insert(
        torch.empty((0, 3)),
        torch.tensor([0.0, 2.0, 0.0]),
    )
    assert empty_basis.shape == (1, 3)
    assert empty_norm == pytest.approx(2.0)


def test_gram_schmidt_rejects_collinear_and_degenerate_inputs() -> None:
    basis = torch.tensor([[1.0, 0.0]])
    with pytest.raises(ValueError, match="collinear"):
        gram_schmidt_insert(basis, torch.tensor([1.0, 0.01]))
    with pytest.raises(ValueError):
        compute_actadd_vector(torch.ones(2), torch.ones(2))
    with pytest.raises(ValueError):
        gram_schmidt_insert(torch.empty((0, 2)), torch.tensor([float("nan"), 1.0]))


def test_norm_preserving_clamp_broadcasts_and_caps_ratio() -> None:
    hidden = torch.tensor(
        [[[3.0, 4.0, 0.0], [1.0, 2.0, 2.0]], [[2.0, 0.0, 1.0], [0.0, 3.0, 4.0]]],
        dtype=torch.float16,
    )
    delta = torch.tensor([100.0, -50.0, 20.0], dtype=torch.float16)
    steered = norm_preserving_clamp(h=hidden, delta=delta, max_norm_ratio=0.25, eps=1e-8)
    before = torch.linalg.vector_norm(hidden.float(), dim=-1)
    after = torch.linalg.vector_norm(steered.float(), dim=-1)
    assert steered.dtype == torch.float16
    assert torch.allclose(before, after, atol=2e-3, rtol=2e-3)
    with pytest.raises(ValueError, match="0.25"):
        norm_preserving_clamp(hidden, delta, max_norm_ratio=0.3)


def test_angular_rotation_preserves_complement_and_zero_angle() -> None:
    residual = torch.tensor([[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0]])
    first, second = torch.eye(3)[:2]
    assert torch.allclose(angular_rotate_2d(residual, first, second, phi_rad=0.0), residual)
    rotated = angular_rotate_2d(residual, first, second, math.pi / 2)
    assert torch.allclose(rotated[:, :2], torch.tensor([[-2.0, 1.0], [-5.0, -4.0]]), atol=1e-6)
    assert torch.equal(rotated[:, 2], residual[:, 2])


def test_low_precision_orthonormality_and_projections() -> None:
    axes = (torch.tensor([1.0, 0.0], dtype=torch.float16), torch.tensor([0.0, 1.0], dtype=torch.float16))
    assert validate_orthonormal_axes(axes)
    assert project(torch.tensor([3.0, -2.0]), axes) == pytest.approx((3.0, -2.0))
    assert not validate_orthonormal_axes((axes[0], torch.tensor([1.0, 0.0], dtype=torch.float16)))


def test_random_null_is_seeded_and_norm_matched() -> None:
    reference = torch.tensor([[3.0, 4.0], [1.0, 2.0]])
    first = make_norm_matched_random_vector(reference, seed=17)
    second = make_norm_matched_random_vector(reference, seed=17)
    assert torch.equal(first, second)
    assert torch.allclose(
        torch.linalg.vector_norm(first, dim=-1),
        torch.linalg.vector_norm(reference, dim=-1),
    )

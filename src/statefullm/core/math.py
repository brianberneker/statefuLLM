"""Pure tensor geometry for contrast axes and residual-stream steering."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from .types import AxisVector


def _vector_tensor(value: torch.Tensor | AxisVector | Sequence[float], name: str) -> torch.Tensor:
    if isinstance(value, AxisVector):
        value = value.vector
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value, dtype=torch.float32)
    if tensor.numel() == 0:
        raise ValueError(f"{name} must not be empty")
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype")
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _work(value: torch.Tensor) -> torch.Tensor:
    return value.float() if value.dtype in (torch.float16, torch.bfloat16) else value


def safe_norm(value: torch.Tensor, *, dim: int | tuple[int, ...] = -1, keepdim: bool = False) -> torch.Tensor:
    """Compute norms in float32 for low-precision values and reject non-finite results."""
    tensor = _vector_tensor(value, "value")
    result = torch.linalg.vector_norm(_work(tensor), dim=dim, keepdim=keepdim)
    if not torch.isfinite(result).all().item():
        raise ValueError("norm is not finite")
    return result


def normalize_vector(value: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    """Return a unit vector, accumulating low-precision norms in float32."""
    tensor = _vector_tensor(value, "value")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    working = _work(tensor)
    norm = torch.linalg.vector_norm(working)
    if not torch.isfinite(norm).item() or norm.item() <= eps:
        raise ValueError("cannot normalize a degenerate vector")
    return (working / norm.clamp_min(eps)).to(dtype=tensor.dtype)


def contrast_direction(
    h_pos: torch.Tensor,
    h_neg: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute the unit ActAdd direction from two finite residual vectors."""
    positive = _vector_tensor(h_pos, "h_pos")
    negative = _vector_tensor(h_neg, "h_neg")
    if positive.shape != negative.shape or positive.device != negative.device:
        raise ValueError("contrast residuals must have matching shapes and devices")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    difference = _work(positive) - _work(negative)
    norm = torch.linalg.vector_norm(difference)
    if not torch.isfinite(norm).item() or norm.item() <= eps:
        raise ValueError("contrast residuals are degenerate")
    return (difference / (norm + eps)).to(dtype=positive.dtype)


def compute_actadd_vector(
    h_pos: torch.Tensor,
    h_neg: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute a unit ActAdd contrast direction without leaving the source device."""
    return contrast_direction(h_pos, h_neg, eps)


def gram_schmidt_insert(
    existing_basis: torch.Tensor,
    candidate: torch.Tensor,
    collinearity_threshold: float = 0.15,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, float]:
    """Insert a normalized candidate into a tensor basis using modified Gram-Schmidt."""
    if not isinstance(existing_basis, torch.Tensor):
        raise TypeError("existing_basis must be a torch.Tensor")
    vector = _vector_tensor(candidate, "candidate")
    basis = existing_basis
    if basis.ndim != 2 or vector.ndim != 1 or basis.shape[1] != vector.shape[0]:
        raise ValueError("existing_basis must be [K,D] and candidate must be [D]")
    if basis.device != vector.device:
        raise ValueError("existing_basis and candidate must share a device")
    if not basis.is_floating_point():
        raise TypeError("existing_basis must have a floating-point dtype")
    if not torch.isfinite(basis).all().item():
        raise ValueError("existing_basis must contain only finite values")
    if not math.isfinite(collinearity_threshold) or collinearity_threshold < 0.15:
        raise ValueError("collinearity_threshold must be at least 0.15")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    basis_work = _work(basis)
    if basis.shape[0] and not validate_orthonormal_axes(tuple(basis_work)):
        raise ValueError("existing_basis must be orthonormal")
    working = _work(vector).clone()
    for row in basis_work:
        row_norm = torch.linalg.vector_norm(row)
        if not torch.isfinite(row_norm).item() or row_norm.item() <= eps:
            raise ValueError("existing basis contains a degenerate vector")
        unit = row / row_norm
        working = working - torch.dot(working, unit) * unit
    residual_norm = torch.linalg.vector_norm(working)
    if not torch.isfinite(residual_norm).item():
        raise ValueError("candidate residual norm is not finite")
    residual_value = float(residual_norm.item())
    if residual_value < collinearity_threshold or residual_value <= eps:
        raise ValueError("candidate is collinear with the existing basis")
    normalized = working / (residual_norm + eps)
    output_dtype = torch.promote_types(basis.dtype, vector.dtype)
    expanded = torch.cat(
        (basis.to(dtype=output_dtype), normalized.unsqueeze(0).to(dtype=output_dtype)),
        dim=0,
    )
    return expanded, residual_value


def validate_orthonormal_axes(
    axes: Sequence[AxisVector | torch.Tensor | Sequence[float]],
    *,
    atol: float = 1e-5,
) -> bool:
    """Validate a finite, equal-dimensional orthonormal basis."""
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and non-negative")
    if not axes:
        return True
    vectors = [_vector_tensor(axis, "axis") for axis in axes]
    shape = vectors[0].shape
    device = vectors[0].device
    if any(vector.ndim != 1 or vector.shape != shape for vector in vectors):
        raise ValueError("axes must be one-dimensional and have matching dimensions")
    if any(vector.device != device for vector in vectors):
        raise ValueError("axes must be on the same device")
    work_vectors = [_work(vector) for vector in vectors]
    tolerance = max(atol, max(torch.finfo(vector.dtype).eps for vector in vectors) * 2)
    for i, vector in enumerate(work_vectors):
        norm = torch.linalg.vector_norm(vector)
        if not torch.isclose(norm, norm.new_tensor(1.0), atol=tolerance, rtol=tolerance):
            return False
        for other in work_vectors[i + 1 :]:
            dot = torch.dot(vector, other)
            if not torch.isclose(dot, dot.new_zeros(()), atol=tolerance, rtol=tolerance):
                return False
    return True


def project(
    vector: torch.Tensor,
    axes: Sequence[AxisVector | torch.Tensor | Sequence[float]],
) -> tuple[float, ...]:
    """Return scalar projections onto a sequence of direction axes."""
    value = _vector_tensor(vector, "vector")
    if value.ndim != 1:
        raise ValueError("vector must be one-dimensional")
    results = []
    for axis in axes:
        direction = _vector_tensor(axis, "axis")
        if direction.shape != value.shape:
            raise ValueError("axis dimensions must match vector")
        if direction.device != value.device:
            direction = direction.to(device=value.device)
        direction = normalize_vector(direction).to(dtype=_work(value).dtype)
        results.append(float(torch.dot(_work(value), direction).item()))
    return tuple(results)


def norm_preserving_clamp(
    h: torch.Tensor,
    delta: torch.Tensor,
    max_norm_ratio: float = 0.25,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply a bounded intervention and restore each residual's original norm."""
    hidden = _vector_tensor(h, "h")
    shift = _vector_tensor(delta, "delta")
    if hidden.shape[-1] != shift.shape[-1]:
        raise ValueError("intervention dimension must match residual's final dimension")
    if hidden.device != shift.device:
        shift = shift.to(device=hidden.device)
    if not math.isfinite(max_norm_ratio) or not 0 <= max_norm_ratio <= 0.25:
        raise ValueError("max_norm_ratio must be finite and between zero and 0.25")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    h = _work(hidden)
    delta = _work(shift)
    try:
        delta = torch.broadcast_to(delta, h.shape)
    except RuntimeError as exc:
        raise ValueError("intervention is not broadcastable to residual") from exc
    original_norm = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
    delta_norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    max_delta = max_norm_ratio * original_norm
    scale = torch.minimum(torch.ones_like(delta_norm), max_delta / (delta_norm + eps))
    clamped = delta * scale
    shifted = h + clamped
    shifted_norm = torch.linalg.vector_norm(shifted, dim=-1, keepdim=True)
    safe_norm = shifted_norm.clamp_min(eps)
    result = torch.where(
        (original_norm > eps) & (shifted_norm > eps),
        shifted * (original_norm / safe_norm),
        h,
    )
    return result.to(dtype=hidden.dtype)


def angular_rotate_2d(
    h: torch.Tensor,
    b1: AxisVector | torch.Tensor | Sequence[float],
    b2: AxisVector | torch.Tensor | Sequence[float],
    phi_rad: float,
) -> torch.Tensor:
    """Rotate the projection in an orthonormal plane, preserving its complement."""
    hidden = _vector_tensor(h, "h")
    first = _vector_tensor(b1, "b1").to(device=hidden.device)
    second = _vector_tensor(b2, "b2").to(device=hidden.device)
    if hidden.shape[-1] != first.numel() or first.shape != second.shape:
        raise ValueError("rotation axes must match the residual's final dimension")
    if not validate_orthonormal_axes((first, second)):
        raise ValueError("angular rotation requires orthonormal axes")
    if not math.isfinite(phi_rad):
        raise ValueError("phi_rad must be finite")
    work = _work(hidden)
    b1 = normalize_vector(first).to(dtype=work.dtype)
    b2 = normalize_vector(second).to(dtype=work.dtype)
    x = (work * b1).sum(dim=-1, keepdim=True)
    y = (work * b2).sum(dim=-1, keepdim=True)
    cosine = math.cos(phi_rad)
    sine = math.sin(phi_rad)
    x_rot = cosine * x - sine * y
    y_rot = sine * x + cosine * y
    result = work + (x_rot - x) * b1 + (y_rot - y) * b2
    if not torch.isfinite(result).all().item():
        raise ValueError("rotated residual is not finite")
    return result.to(dtype=hidden.dtype)


def make_norm_matched_random_vector(
    reference: torch.Tensor,
    seed: int = 0,
) -> torch.Tensor:
    """Create deterministic random vectors with the reference's per-row norm."""
    value = _vector_tensor(reference, "reference")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    working = _work(value)
    generator = torch.Generator(device=value.device)
    generator.manual_seed(seed)
    random = torch.randn(value.shape, dtype=working.dtype, device=value.device, generator=generator)
    reference_norm = torch.linalg.vector_norm(working, dim=-1, keepdim=True)
    random_norm = torch.linalg.vector_norm(random, dim=-1, keepdim=True)
    result = random * (reference_norm / random_norm.clamp_min(torch.finfo(random.dtype).eps))
    if not torch.isfinite(result).all().item():
        raise ValueError("random vector is not finite")
    return result.to(dtype=value.dtype)

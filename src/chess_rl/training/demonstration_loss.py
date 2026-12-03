"""Mathematical demonstration preferences, independent of chess and TD learning."""

import math
from numbers import Real

import torch


def demonstration_preference_loss(
    q_values: torch.Tensor, accepted_mask: torch.Tensor, margin: float,
) -> torch.Tensor:
    """Return a scalar multi-positive large-margin loss over legal actions.

    Inputs are aligned nonempty 1-D tensors on the same device: finite floating
    Q-values and a boolean mask with at least one accepted action. Margin is a
    positive finite real scalar, also representable in the Q dtype.

    Only the best accepted value competes with the best non-accepted value.
    ReLU selects zero gradient at the exact margin boundary. Maxima tied within
    either set share gradients equally. All-accepted inputs return connected
    zero. No action identification, tensor movement or gradient detachment occurs.
    """
    if not isinstance(q_values, torch.Tensor) or not isinstance(accepted_mask, torch.Tensor):
        raise TypeError("q_values and accepted_mask must be tensors")
    if q_values.layout != torch.strided or accepted_mask.layout != torch.strided:
        raise ValueError("Inputs must be dense tensors")
    if not q_values.is_floating_point():
        raise TypeError("q_values must have floating-point dtype")
    if accepted_mask.dtype != torch.bool:
        raise TypeError("accepted_mask must have boolean dtype")
    if q_values.ndim != 1 or q_values.numel() == 0:
        raise ValueError("q_values must be nonempty and one-dimensional")
    if accepted_mask.shape != q_values.shape:
        raise ValueError("accepted_mask must match q_values shape")
    if accepted_mask.device != q_values.device:
        raise ValueError("Inputs must be on the same device")
    if not torch.isfinite(q_values).all():
        raise ValueError("q_values must be finite")
    if not accepted_mask.any():
        raise ValueError("At least one action must be accepted")
    if isinstance(margin, bool) or not isinstance(margin, Real):
        raise TypeError("margin must be a real scalar")
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be positive and finite")
    margin_value = q_values.new_tensor(margin)
    if not torch.isfinite(margin_value) or margin_value <= 0:
        raise ValueError("margin must be positive and finite in the Q dtype")

    if accepted_mask.all():
        return q_values[0] * 0
    gap = q_values[~accepted_mask].amax() - q_values[accepted_mask].amax()
    return torch.relu(gap + margin_value)

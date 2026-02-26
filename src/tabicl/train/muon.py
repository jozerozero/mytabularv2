"""Muon optimizer with optional cautious weight decay.

This implementation follows the common Muon design:
- momentum update for all parameters
- Newton-Schulz orthogonalization for matrix-like parameters
- per-parameter lr multiplier proportional to sqrt(max(shape))

For cautious weight decay, decay is only applied where the update and
parameter have the same sign.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
from torch import Tensor
from torch.optim import Optimizer


def _orthogonalize_newton_schulz(update: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Approximate matrix orthogonalization using Newton-Schulz iterations."""
    if update.ndim != 2:
        raise ValueError("Orthogonalization expects a 2D tensor.")

    # Coefficients used in practical Muon implementations.
    a, b, c = 3.4445, -4.7750, 2.0315

    X = update
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.t()
        transposed = True

    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.t()
    return X


class Muon(Optimizer):
    """Muon optimizer with optional cautious weight decay."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        cautious_weight_decay: bool = True,
        ns_steps: int = 5,
        lr_factor: float = 0.2,
        eps: float = 1e-7,
    ):
        if lr <= 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps: {ns_steps}")
        if lr_factor <= 0:
            raise ValueError(f"Invalid lr_factor: {lr_factor}")
        if eps <= 0:
            raise ValueError(f"Invalid eps: {eps}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            cautious_weight_decay=cautious_weight_decay,
            ns_steps=ns_steps,
            lr_factor=lr_factor,
            eps=eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            weight_decay = group["weight_decay"]
            cautious_weight_decay = group["cautious_weight_decay"]
            ns_steps = group["ns_steps"]
            lr_factor = group["lr_factor"]
            eps = group["eps"]

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients.")

                grad_fp32 = grad.detach().to(torch.float32)

                state = self.state[param]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(param, dtype=torch.float32, memory_format=torch.preserve_format)

                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad_fp32)
                update = grad_fp32.add(buf, alpha=momentum) if nesterov else buf

                if update.ndim >= 2:
                    shape0 = update.shape[0]
                    update_2d = update.reshape(shape0, -1)
                    update_2d = _orthogonalize_newton_schulz(update_2d, steps=ns_steps, eps=eps)
                    update = update_2d.reshape_as(update)
                    update = update * (lr_factor * math.sqrt(max(update_2d.shape)))

                if param.dtype == torch.float32:
                    p_data = param
                else:
                    p_data = param.data.to(torch.float32)

                if weight_decay > 0:
                    if cautious_weight_decay:
                        decay_mask = (update * p_data) > 0
                        p_data.add_(p_data * decay_mask, alpha=-(lr * weight_decay))
                    else:
                        p_data.add_(p_data, alpha=-(lr * weight_decay))

                p_data.add_(update, alpha=-lr)

                if p_data is not param:
                    param.data.copy_(p_data.to(param.dtype))

        return loss

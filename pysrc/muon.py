"""Muon: orthogonalized momentum updates for the 2D block weights.

The Newton-Schulz iteration approximates the orthogonal factor of the SVD
G = U S V^T using only matrix products. Five steps do not reach U V^T exactly:
they map the singular values into a bounded band around 1 (roughly 0.5-1.5).
That is intentional in the Muon reference: maximising the slope at zero is
faster than converging every direction to 1, and the per-direction scale is
absorbed by the update scale. Wei et al. / Jordan's Muon; see SPEC section 6.
"""

import math

import torch

# Quintic iteration from the Muon reference implementation (Jordan, 2024).
_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def newton_schulz(matrix, steps=5, eps=1e-7):
    """Approximate the orthogonal factor U V^T of a 2D matrix.

    `matrix` is a weight-gradient-like tensor [rows, cols]. The result has the
    same shape and singular values in a band around 1, not all exactly 1: the
    quintic deliberately trades exact orthogonality for a larger slope at zero
    and fewer steps. All arithmetic runs in float32: the 2080 Ti has no bf16,
    and the iteration is sensitive to precision.
    """
    if matrix.ndim != 2:
        raise ValueError(f"newton_schulz expects a 2D matrix, got {tuple(matrix.shape)}")

    a, b, c = _NS_COEFFICIENTS
    X = matrix.float()
    X = X / (X.norm() + eps)

    # Iterating on the smaller dimension keeps X @ X.T cheap: for a tall
    # matrix [rows, cols] with rows > cols, work with its transpose instead.
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.mT

    for _ in range(steps):
        A = X @ X.mT  # [small, small]
        X = a * X + (b * A + c * A @ A) @ X

    return X.mT if transposed else X


def _adjusted_lr(lr, mode, shape):
    """Scale the step for a matrix"""
    rows, cols = shape
    if mode == "original":
        return lr * math.sqrt(max(1.0, rows / cols))
    if mode == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(rows, cols))
    raise ValueError(f"Unknown adjust_lr mode: {mode}")


def _orthogonalize(matrix, steps, eps, split):
    """Orthogonalize `matrix`, optionally as independent row blocks.

    `split` is either a block count (the supplied behaviour) or a sequence of
    block heights. GQA needs the latter: a fused qkv has row blocks
    [C, kv_heads*head_dim, kv_heads*head_dim], which are not equal thirds.
    """
    if isinstance(split, int):
        if split == 1:
            return newton_schulz(matrix, steps, eps)
        if split < 1:
            raise ValueError("split must be at least 1")
        if matrix.shape[0] % split:
            raise ValueError(f"Cannot split {tuple(matrix.shape)} into {split} blocks")
        rows = matrix.shape[0] // split
        blocks = matrix.view(split, rows, matrix.shape[1])
        return torch.stack([newton_schulz(block, steps, eps) for block in blocks]).reshape_as(
            matrix
        )

    sizes = tuple(split)
    if not sizes or min(sizes) < 1 or sum(sizes) != matrix.shape[0]:
        raise ValueError(f"Cannot split {tuple(matrix.shape)} into blocks {sizes}")
    return torch.cat(
        [newton_schulz(block, steps, eps) for block in matrix.split(sizes, dim=0)], dim=0
    )


class Muon(torch.optim.Optimizer):
    """Muon: Nesterov momentum followed by Newton-Schulz orthogonalization.

    Only 2D parameters belong here. The tied embedding, the RMSNorm weights and
    any bias stay with AdamW, which the trainer builds separately.

    `split=3` treats a fused [3C, C] qkv weight as three [C, C] matrices and
    orthogonalizes each separately, as SPEC section 6 requires. The update scale
    is then computed from the [C, C] block shape, not from [3C, C]. A sequence
    such as `(C, K*D, K*D)` does the same for the unequal blocks of a GQA qkv.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        weight_decay=0.1,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        eps=1e-7,
        adjust_lr="match_rms_adamw",
        split=1,
    ):
        if adjust_lr not in ("original", "match_rms_adamw"):
            raise ValueError(f"Unknown adjust_lr mode: {adjust_lr}")
        if isinstance(split, int):
            if split < 1:
                raise ValueError("split must be at least 1")
        elif not split or min(split) < 1:
            raise ValueError("split must contain positive block sizes")
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            adjust_lr=adjust_lr,
            split=split,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            momentum = group["momentum"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.ndim != 2:
                    raise ValueError(
                        f"Muon only handles 2D parameters, got {tuple(parameter.shape)}"
                    )
                grad = parameter.grad
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buffer = state["momentum_buffer"]
                buffer.lerp_(grad, 1 - momentum)
                update = grad.lerp(buffer, momentum) if group["nesterov"] else buffer
                split = group["split"]
                update = _orthogonalize(update, group["ns_steps"], group["eps"], split)

                lr = group["lr"]
                parameter.mul_(1 - lr * group["weight_decay"])
                if isinstance(split, int):
                    block_shape = (parameter.shape[0] // split, parameter.shape[1])
                    parameter.add_(update, alpha=-_adjusted_lr(lr, group["adjust_lr"], block_shape))
                else:
                    offset = 0
                    for rows in split:
                        block = parameter[offset : offset + rows]
                        block.add_(
                            update[offset : offset + rows],
                            alpha=-_adjusted_lr(lr, group["adjust_lr"], (rows, parameter.shape[1])),
                        )
                        offset += rows
        return loss


class MuonAdamW:
    """Run Muon and AdamW on disjoint parameter sets behind one interface.

    The trainer only needs `param_groups`, `zero_grad` and `step`. AdamW groups
    come first so the supplied `report()` keeps logging the base learning rate
    (it reads `param_groups[0]["lr"]`); Muon groups carry an `lr_mult` so the
    supplied schedule scales both peaks proportionally.
    """

    def __init__(self, muon, adamw):
        self.muon = muon
        self.adamw = adamw
        self.param_groups = adamw.param_groups + muon.param_groups

    def zero_grad(self, set_to_none=True):
        self.adamw.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        self.adamw.step(closure)
        self.muon.step(closure)

    def state_dict(self):
        return {"adamw": self.adamw.state_dict(), "muon": self.muon.state_dict()}

    def load_state_dict(self, state_dict):
        self.adamw.load_state_dict(state_dict["adamw"])
        self.muon.load_state_dict(state_dict["muon"])

"""Implement target construction and one optimizer update, then run the trainer."""
import torch

from helpers.infrastructure import parse_args, run_training


def make_targets(windows):
    """Split integer windows [B, T+1] into inputs and next-token targets.

    Return two integer tensors [B, T] on the same device, preserving the
    original token order. See assignment.md for the next-token objective.
    """
    return windows[:, :-1], windows[:, 1:]


def train_step(model, optimizer, x, y, precision_context):
    """Perform one optimizer update; return (loss, grad_norm) as floats.

    Enter training mode and clear old gradients. Within precision_context,
    run the model and obtain its loss. Reject a nonfinite loss. Backpropagate,
    clip the total gradient norm to 1.0 (reject nonfinite gradients), then
    update the parameters. grad_norm is the value returned by clip_grad_norm_:
    the total norm before clipping. The supplied caller sets the learning rate.
    precision_context is a context manager, including on CPU.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with precision_context:
        _, loss = model(x, y)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"nonfinite training loss: {loss.item()}")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not torch.isfinite(grad_norm):
        raise FloatingPointError(f"nonfinite gradient norm: {grad_norm.item()}")
    optimizer.step()
    return loss.item(), grad_norm.item()


if __name__ == "__main__":
    run_training(parse_args(), make_targets, train_step)

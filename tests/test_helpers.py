"""Default-compatibility checks for the helper edits (SPEC section 7).

The helper changes must leave the supplied AdamW path identical: same
optimizer, same parameter groups, same first step. The Muon branch is opt-in
and must cover every parameter exactly once.
"""
from contextlib import nullcontext

import torch

from helpers.infrastructure import DEFAULTS, build_optimizer
from model import Config, GPT
from muon import MuonAdamW
from train import make_targets, train_step


def _supplied_adamw(model, config):
    """The optimizer exactly as the supplied infrastructure built it."""
    return torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim >= 2],
         "weight_decay": config["weight_decay"]},
        {"params": [p for p in model.parameters() if p.ndim < 2],
         "weight_decay": 0.0},
    ], lr=config["lr"], betas=(0.9, 0.95))


def test_default_optimizer_is_supplied_adamw():
    torch.manual_seed(0)
    config = dict(DEFAULTS)
    model = GPT(Config(vocab_size=32, context=8, layers=1, heads=2, width=16))

    ours = build_optimizer(model, config)
    reference = _supplied_adamw(model, config)

    assert type(ours) is torch.optim.AdamW
    assert len(ours.param_groups) == len(reference.param_groups) == 2
    for group, expected in zip(ours.param_groups, reference.param_groups):
        assert group["weight_decay"] == expected["weight_decay"]
        assert group["lr"] == expected["lr"]
        assert group["betas"] == expected["betas"]
        assert [id(p) for p in group["params"]] == [id(p) for p in expected["params"]]
        # No lr_mult ever reaches the supplied path.
        assert "lr_mult" not in group


def test_default_first_step_is_unchanged():
    torch.manual_seed(0)
    config = dict(DEFAULTS)
    cfg = Config(vocab_size=32, context=8, layers=1, heads=2, width=16)
    ours = GPT(cfg)
    ours_optimizer = build_optimizer(ours, config)

    torch.manual_seed(0)
    reference = GPT(cfg)
    reference_optimizer = _supplied_adamw(reference, config)

    x, y = make_targets(torch.randint(32, (2, 9)))
    ours_loss, ours_norm = train_step(ours, ours_optimizer, x, y, nullcontext())
    reference_loss, reference_norm = train_step(reference, reference_optimizer, x, y, nullcontext())

    assert ours_loss == reference_loss
    assert ours_norm == reference_norm
    for (_, actual), (_, expected) in zip(ours.named_parameters(), reference.named_parameters()):
        assert torch.equal(actual, expected)


def test_muon_branch_covers_every_parameter_once():
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=32, context=8, layers=2, heads=2, width=16))
    config = dict(DEFAULTS, optimizer="muon", muon_lr=2e-3)
    optimizer = build_optimizer(model, config)

    assert isinstance(optimizer, MuonAdamW)
    covered = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert sorted(covered) == sorted(id(p) for p in model.parameters())

    # qkv is orthogonalized as three [C, C] blocks; the rest as whole matrices.
    assert {group["split"] for group in optimizer.muon.param_groups} == {1, 3}
    # Base lr in group 0; the Muon peak is scaled by muon_lr / lr.
    assert optimizer.param_groups[0]["lr"] == config["lr"]
    assert optimizer.muon.param_groups[0]["lr"] == config["muon_lr"]
    ratio = config["muon_lr"] / config["lr"]
    assert abs(optimizer.muon.param_groups[0]["lr_mult"] - ratio) < 1e-12

    # AdamW keeps the tied embedding and the 1D norm weights only.
    names = {name for group in optimizer.adamw.param_groups
             for name, p in model.named_parameters()
             if any(p is q for q in group["params"])}
    assert "embedding.weight" in names
    assert all(name == "embedding.weight" or name.endswith("norm.weight")
               for name in names)

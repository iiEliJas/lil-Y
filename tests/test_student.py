"""Three behaviour tests written by me"""

import torch

from model import Config, GPT
from muon import Muon
from train import make_targets


def test_future_tokens_do_not_change_past_logits():
    """A later token must not influence earlier positions.

    Expected: edit token 5 of an 8-token sequence. Logits at positions 0..4 are
    bitwise identical to the unedited run, because causal attention only lets
    position i read keys and values at j <= i. Position 5 may change, since
    that token is now different.

    Catches: a missing mask, a mask on the wrong side, or `diagonal=0` instead
    of 1 (a token may not attend to itself, so editing token 5 would leave
    position 5 unchanged as well). All three still return the right shape and a
    finite loss.
    """
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=32, context=8, layers=2, heads=2, width=16)).eval()
    ids = torch.randint(32, (2, 8))

    edited = ids.clone()
    edited[:, 5] = (edited[:, 5] + 1) % 32

    with torch.no_grad():
        before = model(ids)[0]
        after = model(edited)[0]

    assert torch.equal(before[:, :5], after[:, :5])  # positions 0..4 cannot see token 5
    assert not torch.allclose(before[:, 5], after[:, 5])  # position 5 sees itself


def test_muon_step_is_the_same_size_in_every_direction():
    """Muon must not step further along the strongest gradient direction.

    Expected: take an 8x8 gradient whose singular values are 10, 1, 0.1 and
    five 1s. One Muon step with momentum and weight decay off gives an update
    whose singular values all lie within a factor 1.5 of each other, while a
    plain gradient step would keep the 100x spread. Ten times the same
    gradient must give the same step, because the scale is set by the matrix
    shape, not by the gradient's size.

    Catches: a missing or wrong Newton-Schulz orthogonalisation, which would
    leave the update proportional to the gradient spectrum, and a learning
    rate that is not scaled to the matrix shape.
    """
    torch.manual_seed(0)
    left, _ = torch.linalg.qr(torch.randn(8, 8))
    right, _ = torch.linalg.qr(torch.randn(8, 8))
    spectrum = torch.tensor([10.0, 1.0, 0.1, 1.0, 1.0, 1.0, 1.0, 1.0])
    gradient = left @ torch.diag(spectrum) @ right.T

    def step(grad):
        weight = torch.nn.Parameter(torch.zeros(8, 8))
        weight.grad = grad.clone()
        Muon([weight], lr=1e-2, weight_decay=0.0, momentum=0.0, nesterov=False).step()
        return -weight.detach()  # the update that was subtracted from the weight

    update = step(gradient)
    values = torch.linalg.svdvals(update)

    assert values.max() / values.min() < 1.5  # flat spectrum: all directions move equally
    assert torch.allclose(
        update, step(gradient * 10), atol=1e-6
    )  # scaling the gradient should be irrelevant


def test_every_parameter_receives_gradient_from_the_loss():
    """Every weight must be reachable from the loss in one backward pass.

    Expected: after one forward and backward on a batch of normal targets,
    every parameter has a gradient, and that gradient has a nonzero entry. The
    tied embedding is used twice (rows and logits) and must also receive one.

    Catches: a sublayer that is built but never used, for example `up` left out
    of the SwiGLU product, weights merged without `self.out`, or a detached
    residual. The loss stays finite and every shape stays correct, so the
    supplied tests cannot see it; the model just trains worse.

    Misses: it checks that gradient flows, not that the values are right. A
    wrong loss reduction or a swapped input and target would still pass.
    """
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=32, context=8, layers=2, heads=2, width=16))
    x, y = make_targets(torch.randint(32, (2, 9)))

    _, loss = model(x, y)
    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"no gradient for {name}"
        assert parameter.grad.abs().sum() > 0, f"zero gradient for {name}"

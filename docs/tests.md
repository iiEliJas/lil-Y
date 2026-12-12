# The three student tests

All 3 tests i wrote are in `tests/test_student.py`. The supplied tests check shapes, a
finite loss and if one training step runs.

## 1. `test_future_tokens_do_not_change_past_logits`

The test edits token number 5 of a batch of 8-token sequences and recomputes. Logits at positions
0-4 must stay bitwise identical, because position `i` may only read keys at
`j <= i`. Position 5 and the rest must change, because the change attends to it.

**Catches.** This test catches either a missing mask, a mask on the wrong side, or
`diagonal=0` instead of 1.

**Misses.** It checks if it is causal, but not that attention works.
It says nothing about targets, loss or the optimizer.

## 2. Muon: `test_muon_step_is_the_same_size_in_every_direction`

It takes an 8x8 gradient with singular values 10, 1, 0.1 and five 1s, and applies one
Muon step with momentum and weight decay off. The updates singular values must
lie within a factor 1.5 of each other (measured 1.07).
We then compare it with the gradient scaled by x10 which should be irrelevant and give the same result.

**Catches.** A missing or wrong Newton-Schulz orthogonalisation, which leaves the
update proportional to the gradient spectrum, and a step size that follows the
gradient's magnitude instead of the matrix shape.

**Misses.** It checks one 8x8 matrix and two properties, not the exact update.
Momentum, weight decay, the qkv `split=3` scaling and the AdamW groups are untested.

## 3. Training gradient: `test_every_parameter_receives_gradient_from_the_loss`

We do one forward and backward on a normal batch. Every parameter must have a nonzero gradient.

**Catches.** A layer that is built but never used or computed.

**Misses.** It checks that gradients exist, not that they are correct. A wrong
loss reduction, swapped input/target or wrong sign would pass.

## Bug demonstration

I demonstrated the third test with a realistic SwiGLU bug: `up` is built but left
out of the product, so it never receives a gradient. This is the mistake the test
is meant to catch.

### Bug

```diff
--- a/pysrc/model.py
+++ b/pysrc/model.py
@@ -126,7 +126,7 @@ class Block(nn.Module):
         """Transform one block: pre-norm attention, then a gated feed-forward."""
         x = x + self.attn(self.attn_norm(x), cos, sin)
         h = self.ffn_norm(x)
-        return x + self.down(self.act(self.gate(h)) * self.up(h))
+        return x + self.down(self.act(self.gate(h)))
```

### Failing run

```sh
python -m pytest tests/test_student.py::test_every_parameter_receives_gradient_from_the_loss -q --tb=line
```

Output (parameter dump shortened):

```text
F                                                                        [100%]
=================================== FAILURES ===================================
E   AssertionError: no gradient for blocks.0.up.weight
    assert None is not None
     +  where None = Parameter containing:
        tensor([[...]], requires_grad=True).grad
tests/test_student.py:96: AssertionError: no gradient for blocks.0.up.weight
=========================== short test summary info ============================
FAILED tests/test_student.py::test_every_parameter_receives_gradient_from_the_loss - ...
1 failed in 1.96s
```

### Fix

Restore the `* self.up(h)` term:

```diff
-        return x + self.down(self.act(self.gate(h)))
+        return x + self.down(self.act(self.gate(h)) * self.up(h))
```

### Passing run

The same command after the fix:

```text
.                                                                        [100%]
1 passed in 1.85s
```

Full suite after the fix:

```text
$ python -m pytest tests -q
..........                                                               [100%]
10 passed in 3.17s
```

## Running them

```sh
python -m pytest tests -q     # 10 passed: 7 supplied + these 3
```

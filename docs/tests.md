# The three student tests

All 3 tests i wrote are in `tests/test_student.py`. The supplied tests check shapes, a
finite loss and if one training step runs.

## 1. `test_future_tokens_do_not_change_past_logits`

The test edits token number 5 of a batch of 8-token sequences and recomputes. Logits at positions
0-4 must stay bitwise identical, because position `i` may only read keys at
`j <= i`. Position 5 and the rest must change, because the change attends to it.

**Catches.** This test catches either a missing mask, a mask on the wrong side, or `diagonal=0` instead of
1.

## 2. Muon: `test_muon_step_is_the_same_size_in_every_direction`

It takes an 8x8 gradient with singular values 10, 1, 0.1 and five 1s, and applies one
Muon step with momentum and weight decay off. The updates singular values must
lie within a factor 1.5 of each other (measured 1.07).
We then compare it with the gradient scaled by x10 which should be irrelevant and give the same result.

**Catches.** A missing or wrong Newton-Schulz orthogonalisation, which leaves the
update proportional to the gradient spectrum, and a step size that follows the
gradient's magnitude instead of the matrix shape.

## 3. Training gradient: `test_every_parameter_receives_gradient_from_the_loss`

We do one forward and backward on a normal batch. Every parameter must have a nonzero gradient.

**Catches.** A layer that is built but never used or computed.

## Running them

```sh
python -m pytest tests -q     # 10 passed: 7 supplied + these 3
```

# `one_to_many/agnostic/`

**Contract.** One input, N outputs. The input is any fixed-shape tensor, with no further requirement.

**Why this is a real constraint.** Deriving several outputs from a fixed-shape feature works regardless of what the input represents structurally. Several nodes that only need to read the same signal list its key in their own `in`.

**Members**
- `squashed_gaussian.py`: `SquashedGaussianSample`. Reparameterized tanh-squashed Gaussian sample and its log-probability from a mean and a log standard deviation.

**Placement.** A component belongs here iff it declares exactly 1 `in` and at least 2 `out`, and the input places no structural requirement. If the input requires a spatial grid, it is `one_to_many/grid/`.

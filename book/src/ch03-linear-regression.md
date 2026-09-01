# 3. Linear Neural Networks for Regression

Corresponds to [d2l.ai Chapter 3](https://d2l.ai/chapter_linear-regression/index.html).
Code: `cargo run -p d2l-cli -- ch33` (synthetic data), `ch34` (from scratch),
`ch35` (concise), `ch37` (weight decay).

These notes focus on **§3.7 Weight Decay** — the regularization chapter — and
collect the confusions that came up while studying it.

## §3.7 Weight decay (L2 regularization)

### The setup: overfitting you can see

The book makes overfitting undeniable with a deliberately lopsided dataset:

- 200 input features, but only **20 training samples** (100 test samples)
- true model: y = X·(0.01·**1**) + 0.05 + small noise
- with no regularization, a 200-parameter model easily **memorizes** 20 points:
  train loss → ~0 while test loss stays large, and ‖w‖ grows big.

Regularization = any technique that closes that train/test gap by limiting
what the model is allowed to do. Weight decay is the most common one.

### The idea: penalize big weights

Add a penalty on the size of the weights to the loss:

$$
L_{\text{new}}(\mathbf{w}, b) = L(\mathbf{w}, b) + \frac{\lambda}{2} \Vert\mathbf{w}\Vert^2
$$

- λ (lambda) is the knob: λ = 0 → no regularization; bigger λ → stronger pressure
  toward small weights. (The ½ is cosmetic — it makes the derivative come out
  clean: d/dw of (λ/2)‖w‖² is exactly λ·w.)
- Only **w** is penalized, not the bias b — biases shift outputs up/down and
  don't create wiggliness; it's the weights that control how wildly the
  function can bend.

### How decay enters the update

The penalty's gradient is λ·w, so gradient descent on the new loss is:

$$
\mathbf{w} \leftarrow (1 - \eta\lambda)\,\mathbf{w} - \eta\, \nabla L(\mathbf{w}, b)
$$

In plain words, **every SGD step now does two things**:

```
w ← w − η·∇L        the usual learning step (data pulls w toward the pattern)
    − η·λ·w         NEW: the decay step (w shrinks by a fixed PERCENTAGE)
```

It's called "decay" because multiplying by (1 − ηλ) < 1 every step is
exponential shrinkage — like radioactive decay: 100 → 90 → 81 → 72.9 → …

### The confusions, answered

**"Does the weight VALUE shrink, or the UPDATE?"**
The value. Each step subtracts η·λ·w, which is proportional to the current
value. Big gradients can still produce big updates — decay is just a constant
extra drag. Worked example: w = 4.0, η = 0.1, λ = 0.1, gradient = 2.0 →
new w = 4.0 − 0.2 (learning) − 0.04 (decay) = 3.76.

**"Does a big loss make the decay faster toward zero?"**
No — the decay force η·λ·w depends only on |w|, not on the loss. It is *blind
friction*. A big loss means a big gradient, which pushes weights the OTHER way
(away from zero). Decay only wins once the gradient has gone quiet — i.e. when
the weight isn't helping reduce the loss anymore.

**"If weights are pushed toward zero, how can the model learn the pattern?"**
Because the two forces balance at an equilibrium, not at zero:

```
decay force   = η·λ·|w|     ← proportional to |w|, WEAKENS as w shrinks
gradient force = η·|∇L|     ← does NOT depend on |w|
```

A weight the data actually needs is constantly "re-inflated" by its gradient
(leak vs. pump: the leak ∝ water level, the pump is steady — the level settles
where they balance, around w* ≈ ∇L / λ). So:

- **useful weights** settle at a *small but nonzero* equilibrium —
  "size = how much the data wants it ÷ penalty strength"
- **useless/noise weights** have ~zero gradient, so decay wins and they fade
  to ~0

Weight decay doesn't kill learning; it **raises the bar of evidence** a feature
must clear before its weight is allowed to stay large.

**"So will the model eventually stop learning?"**
Decay is not what stops learning. Actual causes: the learning rate being
annealed to ~0, vanishing gradients, or λ set absurdly large
(over-regularization → underfitting: all weights crushed to ~0, train loss
stays high too).

### L1 vs L2, in one table

| | L1 (Lasso) | L2 (Ridge / weight decay) |
|---|---|---|
| penalty | λ·Σ‖wᵢ‖ | λ·Σwᵢ² |
| gradient | constant ±λ, regardless of size | λ·w, proportional to size |
| as w → 0 | pull stays strong → weights hit **exactly 0** | pull fades → weights get small but rarely 0 |
| effect | sparsity / feature selection | smooth shrinkage / stabilization |
| personality | flat tax: aggressive filter | progressive tax: gentle dampener |

Rule of thumb: suspect many irrelevant features → L1; typical deep learning →
L2 (as weight decay). Note: L2-in-the-loss ≡ weight decay only for plain SGD;
with Adam they differ, which is why AdamW exists.

### In the code (`ch37.rs`) — one new line, two places to put it

**Scratch**: the penalty goes in the LOSS. One new line vs §3.4 — autodiff
hands us ∇MSE + λ·w for free:

```rust
let l = mse + l2_penalty(w.clone()).mul_scalar(lambd);
//      └ data loss ┘   └───── (λ/2)·‖w‖² ─────┘
```

**Concise**: the penalty moves into the OPTIMIZER — the loss is untouched,
and every gradient becomes `grad + wd·param` before the step:

```rust
SgdConfig::new().with_weight_decay(Some(WeightDecayConfig::new(wd)))
```

Subtle difference: optimizer-level decay applies to ALL parameters (including
the bias); the book's hand-written version penalizes only w.

**What to look for when running `ch37`**: with λ = 0 the 20 points are
memorized (train loss ≪ test loss, large ‖w‖); with λ = 3 the weight norm
stays small and the train/test gap nearly disappears.

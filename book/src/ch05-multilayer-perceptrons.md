# 5. Multilayer Perceptrons

Corresponds to [d2l.ai Chapter 5](https://d2l.ai/chapter_multilayer-perceptrons/index.html).
Run the code: `cargo run -p d2l-cli -- ch52` (MLP) / `ch56` (dropout).

## §5.2 MLP implementation

Softmax regression is linear: one affine map \\\(XW + b\\). The fix: stack affine
maps with a **nonlinearity** between them:

$$
H = \sigma(XW_1 + b_1), \qquad O = HW_2 + b_2
$$

Without \\\(\sigma\\) the two matrices collapse into one (\\\(W_2W_1\\)) — depth gains
nothing. Default activation: `relu(x) = max(x, 0)` = `x.clamp_min(0.0)`.

### From scratch: `Param<Tensor>` in a `Module`

The book's `MLPScratch` wraps raw tensors in `nn.Parameter`; Burn's equivalent
is `Param<Tensor<B, 2>>` fields in a `#[derive(Module)]` struct:

```rust
#[derive(Module, Debug)]
struct MlpScratch<B: Backend> {
    w1: Param<Tensor<B, 2>>, // (784, 256)
    // ... b1, w2, b2
}
```

`Param::from_tensor` marks each tensor as an autodiff leaf automatically (the
manual `.require_grad()` of earlier chapters), and being a `Module` lets the
trainer's SGD find and update every parameter — no hand-written `sgd_step`.

### The scratch forward pass, line by line (and why)

The rules of "from scratch": only raw tensor arithmetic + autodiff — no
`nn::Linear`, no library loss. The point is to prove an MLP is nothing but
matrix multiplies, vector adds, and a clamp:

```rust
fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
    let n = x.dims()[0];
    let x = x.reshape([n, data::NUM_FEATURES]);            // (n,1,28,28) → (n,784)
    let h = relu(x.matmul(self.w1.val()) + self.b1.val()); // (n,784)·(784,256) → (n,256)
    h.matmul(self.w2.val()) + self.b2.val()                // (n,256)·(256,10) → (n,10)
}
```

1. **`reshape`** — matmul is defined on matrices, so the batch of images
   (n,1,28,28) must become n row-vectors of 784 pixels. (`n` = batch size read
   at runtime; Python's `-1`.)
2. **`x.matmul(w1)`** — the heart of layer 1. Each of the 256 *columns* of
   \\(W_1\\) is a learned **pattern template** over the 784 pixels, and the dot
   product \\(h_{ij} = \sum_k x_{ik} (w_1)_{kj}\\) measures "how strongly does
   image \\(i\\) match pattern \\(j\\)?". So layer 1 = 256 pattern detectors, and
   \\(H\\) is the table of their match scores. (Why 256? A hyperparameter — more
   hidden units = more capacity + more compute. Why is \\(W_1\\) shaped (784,256)
   and not (256,784)? Row-vector convention: samples are rows, so \\(XW\\) keeps
   the batch dim on the left.)
3. **`+ b1`** — every detector gets its own **threshold**: the bias shifts the
   score before the activation decides fire/silent. Shape (1,256) broadcasts
   across all n rows — same thresholds for every image in the batch.
4. **`relu(...)`** — the nonlinearity, and the *entire reason two layers
   exist*. Without it the composition collapses: \\(HW_2 = (XW_1)W_2 =
   X(W_1W_2)\\) — one matrix, i.e. just softmax regression again. ReLU also has
   a meaning: negative match scores are clipped to 0, so a detector either
   **fires** (h > 0) or stays **silent** (h = 0). Bonus: its gradient is 1 or
   0 — cheap and well-behaved for backprop.
5. **second matmul + b2** — the class readout: each of the 10 columns of
   \\(W_2\\) says "how much does each of the 256 patterns vote for this class?".
   Output = logits (n,10), the raw scores the loss consumes.
6. **`.val()`** — `w1` is a `Param` (the wrapper that registers the tensor as
   trainable); `.val()` extracts the actual tensor to do math with. PyTorch's
   `nn.Parameter` unwraps implicitly; Burn makes it explicit.

Why init \\(W \sim \mathcal{N}(0, 0.01^2)\\), \\(b = 0\\)? Small **random** weights
break symmetry (if two hidden units started identical, they'd receive identical
gradients forever and never specialize), while staying small enough that early
logits keep `exp` far from overflow. Zero bias = neutral thresholds.

### The hand-rolled loss: why this formula, then line by line

Three "why" questions come before the code:

- **Why not train on accuracy directly?** Accuracy involves argmax — a step
  function whose gradient is 0 almost everywhere. Gradient descent needs a
  *smooth* signal ("how wrong, and in which direction"), and cross-entropy on
  the logits is smooth.
- **Why \\\(-\\log \\hat{y}_y\\)?** Two properties: (a) monotone — raising the true
  class's probability always lowers the loss; (b) log's shape punishes
  confident mistakes brutally (\\\(p = 0.01 \\to 4.6\\)) while barely rewarding
  confidence past \\\(p \\approx 0.9\\) — exactly the incentive curve we want.
- **Why `.mean()` over the batch?** `backward()` needs one scalar, and the
  mean makes the gradient magnitude independent of batch size (a sum would
  scale the gradient with n).

`MlpScratch` overrides `ImageClassifier::loss` with the fused cross-entropy
(see chapter 4 notes for the derivation \\(-\log\hat{y}_y = -o_y + \log\sum_k e^{o_k}\\)).
It is the SAME loss as ch44 — the pieces are just rearranged so the
mirror is exact:

    ch44 (probabilities):  -log( gather(    softmax(logits), y ) ).mean()
    ch52 (log-space):      -     gather( log_softmax(logits), y )  .mean()

The log moved inside `log_softmax`; the gather-and-negate skeleton is
shared. ch44 stores probabilities and takes `log` at the very end — the
log of a possibly-underflowed probability; ch52 stores LOG-probabilities
directly, so no probability tensor is ever materialized (no overflow,
no log(0)):

```rust
/// log_softmax(o)ₖ = oₖ − log Σⱼ exp(oⱼ)
/// Shift identity (exact):  log Σⱼ exp(oⱼ) = m + log Σⱼ exp(oⱼ − m)
pub fn log_softmax<B: Backend>(logits: Tensor<B, 2>) -> Tensor<B, 2> {
    let m = logits.clone().max_dim(1);            // m = maxⱼ oⱼ, (n,1)
    let shifted = logits.clone() - m.clone();     // oⱼ − m,   all ≤ 0
    let lse = shifted.exp().sum_dim(1).log() + m; // m + log Σⱼ exp(oⱼ−m), (n,1)
    logits - lse // oₖ − log Σⱼ exp(oⱼ):  (n,10) − (n,1) broadcast
}

fn loss(&self, logits: Tensor<B, 2>, y: Tensor<B, 1, Int>) -> Tensor<B, 1> {
    let n = logits.dims()[0] as i32;
    let log_p_true = log_softmax(logits).gather(1, y.reshape([n, 1])); // log ŷ_y
    (-log_p_true).mean()
}
```

- `.max_dim(1)` / `.sum_dim(1)`: reduce over the class axis (dim 1), keep the
  axis as size 1 so the `(n,10) - (n,1)` broadcast aligns per row.
- `.clone()`: Burn ops consume tensors; `logits` is used three times.
- The loss is **not MLP-specific** — it only sees `(n, 10)` logits, however
  many layers produced them. Same loss as softmax regression; the MLP changed
  only the forward. (ch56 reuses this exact `log_softmax` helper.)
- Sanity check, logits `[2.0, 0.5, -1.0]`, true class 0: naive path
  \\(\log(9.41) - 2.0 = 0.241\\); stable path
  \\(2.0 + \log(e^0 + e^{-1.5} + e^{-3}) - 2.0 = 0.241\\). Identical — but logits
  of 1000 would give `inf/inf = NaN` on the naive path.

### Concise

Two `nn::Linear` + `burn::tensor::activation::relu`, trait-default fused CE.
Burn 0.21 has no `nn::Flatten`, so the book's `nn.Flatten()` is the usual
`reshape([n, NUM_FEATURES])` at the top of forward. Both models end with the
same two lines:

```rust
let trainer = Trainer::new(10).with_batch_size(256).with_lr(0.1);
trainer.fit(MlpScratch::<AdB>::init(&device), &dataset, &device);
```

## Burn's training machinery, mapped back to the manual dance

As the examples get more real, more Burn built-ins appear — and it can feel
like they replace the concepts from earlier chapters. They don't: each one is
a *generalization* of a manual step you wrote in ch34/ch37. The reference card:

The manual update you know (ch34):

```rust
let grads = l.backward();                      // autodiff computes ALL gradients
let w_grad = w.grad(&grads).unwrap();          // fish out each param's gradient
w = w - w_grad.mul_scalar(lr);                 // the update: w ← w − η·grad
```

The framework version — same three steps, but for **every parameter at once**:

```rust
// once, before the loop:
let mut optim = SgdConfig::new().init::<AdB, M>();
// each batch:
let grads = GradientsParams::from_grads(l.backward(), &model);
model = optim.step(LR, model, grads);
```

Reading `SgdConfig::new().init::<AdB, LinearRegression<AdB>>()` in pieces:

1. `SgdConfig::new()` — a *settings object*, not an optimizer: "plain SGD, no
   momentum, no weight decay". Same Config→init idiom as
   `LinearConfig::new(784, 10).init(&device)`: the config describes, `init`
   instantiates.
2. `.init::<AdB, M>()` — builds the optimizer *specialized for this backend
   and model type*, because optimizers keep **per-parameter state** (Adam: two
   momentum buffers per parameter tensor; plain SGD: none, but the API is
   uniform). Knowing the model type lets it walk the parameter tree and
   allocate matching state.
3. `optim` is stateful and kept across steps (`mut`); it never owns the model.

How the pieces relate:

```
model  ──contains──▶  Param<Tensor> fields (w1, b1, ...)   ← the weights
                          each Param has a unique ParamId
l.backward() + &model ─▶ GradientsParams: map { ParamId → gradient tensor }
                          (the framework's w.grad(&grads), for every param)
optim.step(lr, model, grads) ─▶ walks the module tree; for each param:
                                param ← param − lr · grads[param_id]
                                returns the UPDATED model
```

`model = optim.step(...)` rebinds the model for the same reason the manual
version rebinds `w = ...`: Burn values are immutable, ops consume and return.
The `#[derive(Module)]` macro generates the tree-walking code, so both
`GradientsParams` and the optimizer find every `Param` without you listing
them (compare ch56's old hand-written `sgd_step`, which listed six params
explicitly).

The summary table — when a framework line feels alien, ask "which manual line
does this replace?":

| manual concept | framework wrapper | what it adds |
|---|---|---|
| tensors + `.require_grad()` | `Param<Tensor>` in `#[derive(Module)]` | params discoverable by tools |
| `w.grad(&grads)` per param | `GradientsParams::from_grads` | keyed map over ALL params |
| `w − lr·grad` per param | `optim.step(lr, model, grads)` | loop over params + optimizer state |
| hyperparams as consts | `SgdConfig` / `AdamConfig` | a named, swappable recipe |
| epoch/batch loop | `Trainer::fit` (d2l-common) | loop written once; models plug in via the `ImageClassifier` trait |

Nothing underneath changes: it is still tensors, `backward()`, and
w ← w − η·∇L — with the parameters discovered by the compiler instead of
listed by hand.

## §5.6 Dropout

During training, zero each hidden activation with probability \\\(p\\) and rescale
survivors by \\\(1/(1-p)\\), so \\\(E[h'] = h\\):

```rust
let mask = Tensor::<B, 2>::random_like(&x, Distribution::Uniform(0.0, 1.0))
    .greater_elem(dropout)
    .float();
x * mask / (1.0 - dropout as f32)
```

At test time dropout is OFF. The book writes `if self.training:`; our spelling
is the `ImageClassifier` trait's two methods — `forward` (eval, dropout off)
and `forward_train` (dropout on) — both delegating to a shared `mlp(x, train)`
helper. `Trainer::fit` calls `forward_train`; `Trainer::accuracy` calls
`forward`. Section 5.6 also uses a higher LR (0.5 vs 0.1) — dropout's noise
needs it.

## §5.7 Kaggle house prices

No new math — the section is the *real-data pipeline*. Run: `cargo run -p d2l-cli -- ch57`.
Data: `curl -sSO` the two CSVs from the d2l mirror into `data/kaggle-house-prices/`
(instructions are printed if missing).

What we hand-write that pandas does in the book:

- **Missing values are `"NA"` strings**, not empty cells — pandas' `read_csv`
  maps them to NaN automatically, we must handle both. (Missing this turns
  numeric columns like `LotFrontage` into 1000-category one-hot monsters.)
- **Numeric columns**: standardize (zero mean, unit variance, ddof=1 like
  pandas) over the concatenated train+test rows; missing → 0 (= the mean).
- **Categorical columns**: one-hot over the union of train+test categories
  (`get_dummies(dummy_na=True)`); 79 raw columns → ~311 features.
- **Target**: log(price) — relative errors matter, and the Kaggle metric
  (RMSLE) is computed on log prices.

Model and training are chapter 3, verbatim: one `nn::Linear(311 → 1)`,
MSE on log prices, **SGD lr=0.01, batch 64, 10 epochs**, k=5 fold CV
(avg validation log mse ≈ 0.18). The submission **ensembles the 5 fold
models**: mean of exp(predicted log price) → `submission.csv`.

Two gotchas worth remembering:

- The current online book uses the chapter-3 `LinearRegression` (SGD, 10
  epochs) — not the Adam/lr=5 of older versions; the old settings diverge
  with modern defaults (verified: torch reference run gave log rmse ≈ 18).
- This section runs on the **CPU (NdArray) backend on purpose**: the data is
  ~2 MB, and the on-GPU narrow/cat/select chain produced nondeterministic
  readback garbage on Wgpu (burn 0.21). The backend for ch57 is declared
  locally in `ch57.rs`, not via the chapter's `lib.rs` switch.

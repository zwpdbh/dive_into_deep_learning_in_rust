# 5. Multilayer Perceptrons

Corresponds to [d2l.ai Chapter 5](https://d2l.ai/chapter_multilayer-perceptrons/index.html).
Run the code: `cargo run -p d2l-cli -- ch52` (MLP) / `ch56` (dropout).

## §5.2 MLP implementation

Softmax regression is linear: one affine map \\(XW + b\\). The fix: stack affine
maps with a **nonlinearity** between them:

$$
H = \sigma(XW_1 + b_1), \qquad O = HW_2 + b_2
$$

Without \\(\sigma\\) the two matrices collapse into one (\\(W_2W_1\\)) — depth gains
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

### The hand-rolled loss, line by line

`MlpScratch` overrides `ImageClassifier::loss` with the fused cross-entropy
(see chapter 4 notes for the derivation \\(-\log\hat{y}_y = -o_y + \log\sum_k e^{o_k}\\)
and why fusing matters):

```rust
fn loss(&self, logits: Tensor<B, 2>, y: Tensor<B, 1, Int>) -> Tensor<B, 1> {
    let n = logits.dims()[0] as i32;
    let row_max = logits.clone().max_dim(1);          // m per sample, (n,1)
    let shifted = logits.clone() - row_max.clone();   // oₖ − m, all ≤ 0
    let lse = shifted.exp().sum_dim(1).log() + row_max; // m + log Σ exp(oₖ−m)
    let o_true = logits.gather(1, y.reshape([n, 1])); // o_y, (n,1)
    (lse - o_true).mean()                             // batch scalar
}
```

- `.max_dim(1)` / `.sum_dim(1)`: reduce over the class axis (dim 1), keep the
  axis as size 1 so the `(n,10) − (n,1)` broadcast aligns per row.
- `.clone()`: Burn ops consume tensors; `logits` is used three times.
- The loss is **not MLP-specific** — it only sees `(n, 10)` logits, however
  many layers produced them. Same loss as softmax regression; the MLP changed
  only the forward.
- Sanity check, logits `[2.0, 0.5, −1.0]`, true class 0: naive path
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

## §5.6 Dropout

During training, zero each hidden activation with probability \\(p\\) and rescale
survivors by \\(1/(1-p)\\), so \\(E[h'] = h\\):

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

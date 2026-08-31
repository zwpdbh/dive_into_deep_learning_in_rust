# 4. Linear Neural Networks for Classification

Corresponds to [d2l.ai Chapter 4](https://d2l.ai/chapter_linear-classification/index.html).
Run the code: `cargo run -p d2l-cli -- ch44` (from scratch) / `ch45` (concise).

These notes collect the concepts that came up while reviewing §4.4–§4.5: tensor
shapes, softmax vs. logits, cross-entropy, and the shared `Trainer` pattern.

## Anatomy of a minibatch: why tensors are 4-D

A single grayscale image is 3-D: **(C, H, W)** = (channels, height, width).
Fashion-MNIST is `(1, 28, 28)` — one channel (RGB would have 3; the channel
axis exists because convolutions are defined over channels). A minibatch stacks
N images along a new leading axis:

```
(256, 1, 28, 28)
  │    │   │   └─ W: width  (28)
  │    │   └───── H: height (28)
  │    └───────── C: channels (1 = grayscale)
  └────────────── N: batch size — which image in the batch
```

So `x[17, 0, 5, 12]` = row 5, column 12 of the 18th image. The dataloader's
`SelectRows` for rank-4 tensors slices along dim 0 to carve out batches.

## The flatten: `reshape([n, NUM_FEATURES])`

A linear layer's math \\(XW + b\\) needs a **matrix**: \\(W\\) is (784, 10), so \\(X\\)
must be (n, 784). Hence at the top of every `forward`:

```rust
let n = x.dims()[0];
let x = x.reshape([n, data::NUM_FEATURES]); // (n,1,28,28) → (n,784)
```

- `n` **is the batch size, read at runtime** — 256 for normal batches, 96 for
  the last partial one, 1000 in eval chunks. Hardcoding 256 would corrupt the
  other cases. It plays the role of Python's `-1` in
  `X.reshape((-1, num_inputs))` ("infer this dim"); Burn's `reshape` takes
  explicit dims, so `dims()[0]` is the idiom.
- We flatten **in the model, not the loader** (the book's `nn.Flatten()`):
  CNN chapters will need the spatial structure, so the pipeline keeps 4-D and
  each model decides.
- The weight shape itself is defined where the parameters are allocated:
  scratch — `Tensor::random([NUM_FEATURES, NUM_CLASSES], ...)`; concise —
  `LinearConfig::new(NUM_FEATURES, NUM_CLASSES)`. Burn tensor *types* don't
  encode sizes; (784, 10) exists only as a runtime shape.

## Reductions: why `max_dim(1)` / `sum_dim(1)`

After \\(XW + b\\), `logits` is `(n, 10)`: dim 0 = which sample, dim 1 = which
class. Softmax and cross-entropy normalize **per sample over the 10 classes** —
always dim 1. `max_dim(1)` on `(n, 10)` yields `(n, 1)`: it *keeps* the reduced
axis as size 1 (PyTorch's `keepdim=True`), which is exactly what makes the next
broadcast line up: `(n,10) − (n,1)` subtracts each row's max from that row.
`max_dim(0)` would mix samples together; a dropped-to-`(n,)` shape would
misalign (broadcasting pairs from the trailing axis).

## Math notation ↔ tensor ops

The recurring confusion when reading the code: math is written **with indices
per element**, tensor ops act on **whole arrays**. The translation rule:

> Every index ↔ a tensor dimension. An index that disappears in the result
> (summed/maxed over) ↔ a reduction on that dim. An index shared by two
> tensors that contracts ↔ `matmul`:
>
> $$o_{ij} = \sum_k x_{ik}\, w_{kj} \quad\Longleftrightarrow\quad \texttt{x.matmul(w)}$$

Almost every op belongs to one of four families:

| family | math look | Burn ops | shape |
|---|---|---|---|
| elementwise (1-to-1) | \\(e^x\\), \\(\log x\\), \\(\max(x,0)\\) | `.exp()` `.log()` `.clamp_min(0.0)` `+` `*` | unchanged |
| reduction (index disappears) | \\(\sum_k\\), \\(\max_k\\), mean | `.sum_dim(1)` `.max_dim(1)` `.mean()` | that dim → 1 |
| contraction (shared index cancels) | \\(\sum_k x_{ik} w_{kj}\\) | `.matmul(..)` | (n,k)·(k,m)→(n,m) |
| movement (no arithmetic) | flatten, pick entry \\(y_i\\) | `.reshape(..)` `.gather(..)` `.narrow(..)` | rearranged |

The dictionary below is organized by **where in the training pipeline** each
op lives — that's the fastest way to recognize them in the wild.

### In `forward` — turning a batch of images into class scores

| math | what it means here | Burn |
|---|---|---|
| flatten (n,1,28,28)→(n,784) | a linear layer needs a matrix, not images | `x.reshape([n, NUM_FEATURES])` — first line of every `forward` |
| \\(o_{ij} = \sum_k x_{ik} w_{kj}\\), i.e. \\(O = XW\\) | the layer itself; the pixel index \\(k\\) contracts | `x.matmul(self.w.val())` (scratch) or `self.net.forward(x)` (concise) |
| \\(O + b\\) | same bias row added to every sample | `+ self.b.val()` — broadcasting (n,10)+(1,10) |
| \\(\max(x, 0)\\) | ReLU activation (chapter 5) | `x.clamp_min(0.0)` or `burn::tensor::activation::relu(..)` |
| \\(\mathbb{1}[u > p]\\), \\(u \sim U(0,1)\\) | dropout mask: keep each unit w.p. \\(1-p\\) (§5.6) | `Tensor::random_like(&x, Distribution::Uniform(0.0,1.0)).greater_elem(p).float()` |
| \\(x \cdot \text{mask} / (1-p)\\) | dropout rescale, keeping \\(E[h'] = h\\) | `x * mask / (1.0 - dropout as f32)` |
| \\(e^x\\) on shifted logits | inside softmax (§4.4's `forward`) | `shifted.exp()` then `exp.clone() / exp.sum_dim(1)` |

### In `loss` — comparing scores with the true labels

| math | what it means here | Burn |
|---|---|---|
| \\(m_i = \max_k o_{ik}\\) | per-row max, the log-sum-exp stability shift | `logits.max_dim(1)` → (n,1) |
| \\(\log \sum_k e^{o_k - m}\\) | softmax normalizer, in log-space | `shifted.exp().sum_dim(1).log()` |
| pick \\(o_{i,\,y_i}\\) / \\(\hat{y}_{i,\,y_i}\\) | the TRUE class's entry, per sample | `.gather(1, y.reshape([n, 1]))` |
| \\(-\log \hat{y}_{y_i}\\) | cross-entropy, per sample | `-p_true.log()` (ch44) / `lse - o_true` (ch52) |
| \\(\frac{1}{n} \sum_i l_i\\) | average over the batch → scalar | `.mean()` — last step of every `loss()` |

### In evaluation — predictions and accuracy (`Trainer::accuracy`)

| math | what it means here | Burn |
|---|---|---|
| \\(\arg\max_k o_{ik}\\) | predicted class = highest score | `logits.argmax(1)` |
| \\([\hat{y}_i = y_i]\\) | 1 if prediction matches, else 0 | `.equal(y.reshape([n, 1]))` |
| \\(\frac{1}{n}\sum_i [\hat{y}_i = y_i]\\) | accuracy = fraction correct | `.float().mean()` (or `.sum()` when counting hits per chunk) |

### In the data pipeline — before the model sees anything

| math | what it means here | Burn |
|---|---|---|
| slice rows \\(i \in [s, s+L)\\) | carve one minibatch / eval chunk | `t.narrow(0, start, len)` (eval), `SelectRows::select_rows` (shuffled batches) |
| \\(x / 255\\) | scale pixels to [0, 1] at load time | inside `fashion_mnist::load` |

So when you meet a formula: find its indices, ask *which survive / reduce /
contract*, then ask *which phase am I in* — and the tensor op is determined.

## Logits vs. probabilities vs. softmax

```
LOGITS        o = [2.0, 0.5, -1.0]      raw model output, unbounded; only
                                        RELATIVE differences matter
SOFTMAX       a converter: ŷⱼ = exp(oⱼ) / Σₖ exp(oₖ)
PROBABILITIES ŷ = [0.785, 0.175, 0.039]  in (0,1), sums to 1; human-readable
```

- The model natively speaks logits; probabilities are a *view* computed for
  humans/decisions. Even classification (`argmax`) skips softmax — it's
  monotone, so argmax(logits) = argmax(probabilities).
- Softmax is **many-to-one**: `softmax(o) = softmax(o + c)`. Probabilities
  can't be converted back to logits — information is lost.
- Probabilities are fragile in f32: tiny values underflow to exactly 0.0
  (logit −103 or below). Log-space keeps distinctions probability-space
  destroys — the root cause behind the fused loss below.

## Cross-entropy, two ways

Per sample: \\(l_i = -\log \hat{y}_{y_i}\\) — minus-log-probability of the TRUE
class (0.9 → 0.105; 0.01 → 4.6; confidently wrong → ∞).

**§4.4 (from scratch)**: forward returns probabilities, loss picks the true
class's entry with `gather`:

```rust
let p_true = y_hat.gather(1, y.reshape([n, 1])); // ŷ[i, yᵢ] — PyTorch's
-p_true.log()                                    // y_hat[range(n), y]
```

`gather` needs the index tensor to have the same rank as the source, hence
`y.reshape([n, 1])` — a column of per-row class indices.

**§4.5 (concise) / ch52 scratch**: substitute softmax's definition and the
`log` cancels the numerator's `exp` — the probability tensor was a middleman:

$$
-\log \frac{e^{o_y}}{\sum_k e^{o_k}} \;=\; -o_y + \log \sum_k e^{o_k}
$$

Two terms straight from the logits: "minus the true class's score" (reward)
plus "log of total evidence" (punishes strong rivals). No softmax, no
probabilities.

### Numerical stability: the log-sum-exp trick

`exp(88)` already overflows f32. Factor out the row max \\(m\\) (free, since
softmax is shift-invariant):

$$
\log \sum_k e^{o_k} = m + \log \sum_k e^{o_k - m}
$$

Every exp argument is ≤ 0, so nothing overflows; and unlike the two-step
version, `o_y` itself is never exponentiated, so a very negative true-class
logit yields a large *finite* loss instead of `exp → 0 → log(0) → ∞`.

### ⚠ The double-softmax trap

`CrossEntropyLoss`'s contract is "input = logits" — it applies softmax
internally. Feed it probabilities and you get `softmax(softmax(o))`: inputs to
the second softmax lie in (0,1), so every `exp` lands in [1, e] and the
distribution is crushed toward uniform. With 10 classes, confidence is capped
at \\(e/(e+9) \approx 0.232\\), so the loss can never go below
\\(-\log 0.232 \approx 1.46\\) — even for perfect predictions. Signature symptom:
loss plateaus ≈1.5 while accuracy crawls up. No error anywhere; it's a purely
semantic bug. Rule: **softmax and CrossEntropyLoss never both appear in one
pipeline** — either softmax yourself + plain NLL (ch44), or emit logits and
let the fused loss do it (ch45).

## Scratch → concise: the two swaps

| piece | §4.4 (scratch) | §4.5 (concise) |
|---|---|---|
| params | `w`, `b`: `Param<Tensor<B,2>>` × 2 | `net: Linear<B>` (bundles W+b) |
| init | manual `Tensor::random(Normal(0,0.01))`, `zeros` | `LinearConfig::new(784,10).with_initializer(...)` |
| forward | `softmax(x.matmul(w) + b)` → probabilities | `net.forward(x)` → raw logits |
| loss | override: hand-written `gather` + `−log` | trait default: fused CE on logits |

Swap 1 (params → `Linear`) collapses init and forward. Swap 2 (hand loss →
fused CE) removes softmax from forward — hence logits out. Everything else
(module derive, flatten, trainer, hyperparameters, the math) is identical.
That's the point of §4.5: same model, framework parts.

## The Trainer pattern: `d2l.Trainer` in Rust

The book's scaffolding — `trainer = d2l.Trainer(max_epochs=10);
trainer.fit(model, data)` — lives in `d2l-common::trainer`:

```rust
pub trait ImageClassifier<B: Backend>: Module<B> {
    fn forward(&self, images: Tensor<B, 4>) -> Tensor<B, 2>;       // inference
    fn forward_train(&self, images: Tensor<B, 4>) -> Tensor<B, 2> { self.forward(images) }
    fn loss(&self, logits: ..., y: ...) -> ... { /* default: fused CE */ }
}
```

- The trait is d2l's `d2l.Classifier`: `training_step` = `loss(forward(x), y)`.
- `loss` is **overridable**: scratch models plug in hand-written math (ch44's
  `−log ŷ_y`; ch52's log-sum-exp), concise models take the default.
- `forward_train` (default = `forward`) is the Rust spelling of the book's
  `if self.training:` — dropout models (§5.6) override it to enable dropout.
- `Trainer` owns the loop: shuffled minibatches, CPU→GPU upload per step, SGD,
  per-epoch loss + test accuracy. "From scratch" describes the *model*, not
  re-writing the epoch loop — the book's scratch sections use `d2l.Trainer`
  too.

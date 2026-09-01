# 7. Convolutional Neural Networks

Corresponds to [d2l.ai Chapter 7](https://d2l.ai/chapter_convolutional-neural-networks/index.html).
Run the code: `cargo run -p d2l-cli -- ch72` (conv from scratch) / `ch76` (LeNet).

## §7.1 Why convolutions at all?

The MLP flattens each image to 784 numbers — it has no idea two pixels are
neighbors. A convolution builds in two priors:

- **Locality**: a feature (edge, texture) is computed from a small window only.
- **Translation invariance**: the same kernel weights are reused at every
  position ("weight sharing").

Payoff in parameter count: the MLP's first layer needs 784×256 ≈ 200k weights
for position-specific patterns; LeNet's conv layers need ≈ 2.6k weights for
position-invariant ones.

## §7.2 Cross-correlation from scratch

The operation ("convolution" in deep learning; a true convolution flips the
kernel first, and everyone skips the flip):

$$
Y[i, j] = \sum_a \sum_b X[i{+}a, j{+}b] \cdot K[a, b]
$$

Output shape: (H − kh + 1, W − kw + 1). Our `corr2d` is the book's nested
loop: `narrow` the window, elementwise `*`, `.sum()`.

A kernel is just a tiny bundle of learnable weights — the kernel-learning demo
proves it by running plain SGD (ch34's dance, no Module needed) until a random
(1,2) kernel becomes ≈ [1, −1], the edge detector. Convolution is not a special
algorithm, just a different weight layout.

## §7.3–7.5 Padding, stride, channels, pooling

- **Output size per dim**: floor((n + 2p − k) / s) + 1. Padding p adds a zero
  border so edge pixels get equal coverage (Burn:
  `PaddingConfig2d::{Valid, Same, Explicit(top,left,bottom,right)}`);
  stride s downsamples.
- **Channels**: conv weight shape [out, in, kh, kw] — each output channel is a
  full (in, kh, kw) detector whose per-channel responses are summed. One input
  image (1 channel) → 6 detectors; 6 feature maps → 16 higher-level detectors.
- **Pooling**: max keeps the strongest response in a window (robust to small
  shifts), avg smooths. Layers stride by the pool size (no overlap).

## §7.6 LeNet on Fashion-MNIST

```
(n,1,28,28) → Conv2d[1→6, k5, pad 2] → sigmoid → AvgPool(2,2) → (n,6,14,14)
            → Conv2d[6→16, k5]       → sigmoid → AvgPool(2,2) → (n,16,5,5)
            → flatten (n,400) → Linear(400→120) → sigmoid
                              → Linear(120→84)  → sigmoid → Linear(84→10)
```

Book hyperparameters: Xavier-uniform init (`Initializer::XavierUniform`),
SGD lr=0.1, batch 128, 10 epochs.

The modularity payoff: `LeNet` satisfies the `ImageClassifier` contract
(images (n,1,28,28) → logits (n,10)) as-is, so the shared `Trainer` from
d2l-common trains it with zero changes — same `trainer.fit(model, data)` story
as the book. Expect test acc ≈ 0.90, visibly above the MLP's ~0.85.

Gotcha: conv layers are much heavier than matmuls — this run takes minutes,
not seconds, even on the GPU.

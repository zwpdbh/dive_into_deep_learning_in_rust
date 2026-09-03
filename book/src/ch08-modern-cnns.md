# 8. Modern Convolutional Neural Networks

Corresponds to [d2l.ai Chapter 8](https://d2l.ai/chapter_convolutional-modern/index.html).
Run the code: `cargo run -p d2l-cli -- ch82` (VGG) / `ch83` (NiN) / `ch84` (Inception block) / `ch85` (BatchNorm) / `ch86` (ResNet).
All models train on native 28×28 Fashion-MNIST via the shared Trainer (the
book resizes to 224/96 — the GAP-headed nets don't care about input size).

## How to read this chapter (fast path)

Chapter 8 is a museum tour of seven architectures. They are NOT all equally
important — for building real applications (e.g. the game-icon classifier),
the fast path is:

| Section | Verdict | Why |
|---|---|---|
| §8.1 AlexNet | skim | historical; but note **ReLU replaces sigmoid** and dropout after conv layers |
| §8.2 VGG | skim | one idea worth keeping: **stacked 3×3 convs** beat one big kernel |
| §8.3 NiN | **read** | 1×1 convs + **global average pooling** → input-size-agnostic nets |
| §8.4 GoogLeNet | skim | one idea: 1×1 conv as a cheap **channel bottleneck** — the Inception **block** is ported in `ch84` (branches + `Tensor::cat`), the full network is not |
| §8.5 BatchNorm | **read** | in every modern net; you must understand it to use pretrained models |
| §8.6 ResNet | **read** | the backbone you'll fine-tune in §14.2 |
| §8.7 DenseNet | skip | ResNet with concat instead of add; rarely the first choice today |

## The recurring design pattern

Every architecture in this chapter is the same skeleton at bigger scale —
conv block → downsample, repeated, then a classifier head:

- **Kernel**: 3×3, stride 1, padding 1 ("same" output). Stacking two 3×3
  convs gives a 5×5 receptive field with fewer weights and one extra
  nonlinearity (VGG's insight).
- **Downsample**: halve resolution per stage (stride-2 conv or 2×2 pool):
  224 → 112 → 56 → 28 → 14 → 7.
- **Channels**: roughly double when resolution halves (64 → 128 → 256 → 512),
  keeping per-layer compute roughly constant.
- **Head**: end with a small spatial map (or 1×1 via global pooling), then a
  Linear to `num_classes`.

## §8.3 NiN — the two ideas that survived

1. **1×1 convolution**: a conv with kernel [1,1] sees no spatial neighborhood
   — it is a per-pixel MLP over the *channel* axis. Shape (n,c,h,w) stays
   (n,c',h,w). Uses: mix channels, change channel count cheaply, add
   nonlinearity without touching spatial structure.
2. **Global average pooling (GAP)**: average each channel's whole h×w map to
   one number: (n,c,h,w) → (n,c,1,1). This removes the flatten+Linear
   boundary entirely — the classifier input is just `c`, so **the same
   network accepts any input size** (no more hard-coded `16*5*5` like ch76).

```rust
// Burn 0.21 — the size-agnostic head
gap: AdaptiveAvgPool2dConfig::new([1, 1]).init(),   // (n,c,h,w) → (n,c,1,1)
fc:  LinearConfig::new(c, num_classes).init(device),
```

GAP is also why modern nets don't need the giant fc1 of LeNet: it removes
most of the parameters (LeNet's fc layers hold ~99% of its weights).

## §8.5 Batch Normalization

Problem: as earlier layers update during training, the *distribution* of
inputs to later layers keeps shifting, forcing small learning rates and
careful init. BN fixes each layer's input distribution by normalizing over
the minibatch, then re-adding learnable scale γ and shift β:

$$
\hat{x} = \frac{x - \mu_{\text{batch}}}{\sqrt{\sigma^2_{\text{batch}} + \epsilon}}, \qquad y = \gamma \hat{x} + \beta
$$

- Applied per-channel: for conv nets, μ and σ are computed over
  (batch × spatial positions) of each channel map.
- **Train vs eval differ**: training uses batch statistics; inference uses
  running averages accumulated during training (Burn stores them as
  `RunningState` in the module).
- Typical placement: `Conv → BatchNorm → ReLU` (the book puts BN before the
  activation).

```rust
// Burn 0.21 — num_features = channel count; epsilon/momentum have defaults
bn: BatchNormConfig::new(64).init(device),  // for a (n,64,h,w) tensor
```

⚠ Burn gotcha (demonstrated in `ch85`): `BatchNorm` (and `Dropout`) pick
train vs. inference mode from `B::ad_enabled(device)`, not a module flag —
on the `Autodiff` backend they ALWAYS behave as training, even during eval.
The idiom for a real eval is `model.valid()` (converts to the inner
autodiff-off backend), then BN uses its running stats.

Practical effect: allows much larger learning rates and makes deep nets
trainable at all; mildly regularizing. Every pretrained model you'll meet in
§14.2 has BN baked in — if you fine-tune one, you inherit its running stats.

## §8.6 ResNet — the one architecture to internalize

Adding layers past ~20 *hurts* plain nets (VGG-style): deeper ≠ better
because optimization fails, not just overfitting. ResNet's fix is the
**residual block**: instead of learning F(x), learn the *residual* F(x) − x
and add the input back:

$$
y = \mathcal{F}(x) + x
$$

- If the extra layers are useless, they can just learn F(x) ≈ 0 and the block
  degrades gracefully to identity — depth can no longer hurt.
- When F changes the shape (stride 2, or different channel count), the
  shortcut needs a matching 1×1 conv: `y = F(x) + W_s·x`.
- A ResNet is: one stem conv → 4 stages of residual blocks (halving
  resolution, doubling channels per stage) → **GAP** → Linear. Notice it uses
  every idea from this chapter: 3×3 stacks (VGG), BN after each conv, GAP
  head (NiN).

Why you care: §14.2's fine-tuning recipe is "take a pretrained ResNet,
replace the final Linear with your own class count, train briefly". ResNet +
GAP + fine-tuning is the standard answer to "I have a small custom image
dataset" — exactly the game-icon problem.

## §8.1, §8.2, §8.4, §8.7 in one paragraph each (skim notes)

- **AlexNet (2012)**: LeNet scaled up (5 convs, 3 fc, 60M params) + ReLU
  (trains ~6× faster than sigmoid: no vanishing gradient for x>0) + dropout
  + GPU training. It started the deep-learning era; nothing in it is still
  best practice, but ReLU-over-sigmoid is permanent.
- **VGG (2014)**: the "block" as the design unit — repeat
  [n×(conv 3×3 pad 1 + ReLU) → maxpool 2]. Deep, uniform, simple; wasteful
  in parameters (the fc head again), so it's now mostly a feature extractor.
- **GoogLeNet (2014)**: Inception block = parallel 1×1, 3×3, 5×5, pool
  branches concatenated, with 1×1 convs as bottlenecks to keep cost down.
  Idea to keep: 1×1 convs control channel count cheaply.
- **DenseNet (2017)**: ResNet but *concatenate* x to F(x) instead of adding.
  Nice parameter efficiency, extra memory cost; safe to skip.

## For the game-icon app, from this chapter you need

1. GAP head (§8.3) so icon crops of any size work — or just resize crops to a
   fixed size and keep a small fc head; both fine.
2. BN (§8.5) understood at the "what it normalizes, train-vs-eval" level —
   it comes with any pretrained model.
3. ResNet (§8.6) as the architecture you'll fine-tune in §14.2.

Everything else in ch8 is background culture. The next chapters that matter
for the app: §14.1 (image augmentation — your data multiplier) and §14.2
(fine-tuning — the actual recipe).

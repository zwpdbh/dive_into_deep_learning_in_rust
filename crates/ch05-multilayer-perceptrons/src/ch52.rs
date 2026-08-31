//! §5.2 Implementation of Multilayer Perceptrons
//! https://d2l.ai/chapter_multilayer-perceptrons/mlp-implementation.html
//! (with §5.1's activation functions folded in as helpers)
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! §4.4/§4.5's softmax regression is LINEAR: one affine map X·W + b. Its
//! capacity is limited by that. The fix (§5.1): stack affine maps with a
//! NONLINEAR activation σ between them:
//!
//!   H = σ(X·W₁ + b₁)      ← hidden layer (§5.1.1)
//!   O = H·W₂ + b₂         ← output logits
//!
//! Without σ the two matrices would collapse into one (W₂W₁) — stacking
//! affines gains nothing. σ is what makes depth meaningful. §5.1.2's menu:
//!     relu(x)    = max(x, 0)            ← the default choice; cheap, sparse
//!     sigmoid(x) = 1 / (1 + e⁻ˣ)        ← squashes to (0,1); saturates
//!     tanh(x)    = (eˣ − e⁻ˣ)/(eˣ + e⁻ˣ) ← squashes to (−1,1); 0-centered
//!
//! Same dataset (Fashion-MNIST), same SGD loop as chapter 4 — the only new
//! machinery is one more matrix and a clamp. Again BOTH ways:
//!   1. FROM SCRATCH: 4 raw parameter tensors, hand-written ReLU, hand-written
//!      log-sum-exp cross-entropy.
//!   2. CONCISE: two `nn::Linear` + `burn::tensor::activation::relu`.
//!
//! BOTH are trained by the shared `d2l_common::trainer::Trainer` — exactly
//! like the book, where even the from-scratch section ends with:
//!   trainer = d2l.Trainer(max_epochs=10)
//!   trainer.fit(model, data)
//! "From scratch" is about the MODEL (params, forward, loss), not about
//! re-writing the epoch loop. (The fully manual SGD dance from §3.4 —
//! `from_inner(…).require_grad()` — lives in ch34/ch44.)
//!
//! Run with: cargo run -p d2l-cli -- ch52
//! (Backend switch lives in lib.rs: Wgpu/GPU by default, NdArray<f32> for CPU.)

use crate::AdB;
use burn::module::{Module, Param};
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Distribution, Int, Tensor};
use d2l_common::fashion_mnist as data;
use d2l_common::trainer::{ImageClassifier, Trainer};

// Hyperparameters — same values as the book.
const NUM_HIDDENS: usize = 256;
const BATCH_SIZE: usize = 256;
const LR: f64 = 0.1;
const NUM_EPOCHS: usize = 10;

// ── §5.1.2 Activation Functions (from scratch) ──────────────────────────────

/// Python (d2l):  def relu(X): return torch.clamp(X, min=0)
fn relu<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    x.clamp_min(0.0) // kills negative pre-activations; gradient is 0 or 1
}

/// Python (d2l):  def sigmoid(X): return 1 / (1 + torch.exp(-X))
fn sigmoid<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    ((-x).exp() + 1.0).recip() // 1 / (1 + e⁻ˣ), squashes to (0, 1)
}

/// Hyperbolic tangent — Burn ships it as a built-in (like torch.tanh).
fn tanh<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    x.tanh()
}

// ── §5.2.1 Implementation from Scratch ──────────────────────────────────────

/// The mirror of ch44's `softmax`, computed in LOG-space:
///   log_softmax(o)ₖ = oₖ − log Σⱼ exp(oⱼ)
///
/// The inner `log Σⱼ exp(oⱼ)` is computed with the shift identity (exact, not
/// approximate — factor exp(m) out of the sum, log turns the product into +m):
///   log Σⱼ exp(oⱼ) = m + log Σⱼ exp(oⱼ − m),     m = maxⱼ oⱼ  (per row)
/// After the shift every exponent is ≤ 0, so exp can't overflow — and m cancels
/// in the final result, so the shift never changes the math. ch44 stores
/// PROBABILITIES and takes −log after picking the true class; storing
/// LOG-probabilities directly means no probability tensor is ever materialized.
pub fn log_softmax<B: Backend>(logits: Tensor<B, 2>) -> Tensor<B, 2> {
    let m = logits.clone().max_dim(1); // m = maxⱼ oⱼ, (n,1)
    let shifted = logits.clone() - m.clone(); // oⱼ − m,   all ≤ 0
    let lse = shifted.exp().sum_dim(1).log() + m; // m + log Σⱼ exp(oⱼ−m), (n,1)
    logits - lse // oₖ − log Σⱼ exp(oⱼ):  (n,10) − (n,1) broadcast
}

// Python (d2l):
//   class MLPScratch(d2l.Classifier):
//       def __init__(self, num_inputs, num_outputs, num_hiddens, lr, sigma=0.01):
//           super().__init__()
//           self.W1 = nn.Parameter(torch.randn(num_inputs, num_hiddens) * sigma)
//           self.b1 = nn.Parameter(torch.zeros(num_hiddens))
//           self.W2 = nn.Parameter(torch.randn(num_hiddens, num_outputs) * sigma)
//           self.b2 = nn.Parameter(torch.zeros(num_outputs))
//
// `Param<Tensor>` is Burn's `nn.Parameter`: raw tensors WE create and wire up
// (no nn::Linear), registered as a `Module` so the trainer's SGD can find and
// update them. `Param::from_tensor` marks each as an autodiff leaf (the
// manual `.require_grad()` of earlier chapters) automatically.

#[derive(Module, Debug)]
struct MlpScratch<B: Backend> {
    w1: Param<Tensor<B, 2>>, // (784, 256)
    b1: Param<Tensor<B, 2>>, // (1, 256)
    w2: Param<Tensor<B, 2>>, // (256, 10)
    b2: Param<Tensor<B, 2>>, // (1, 10)
}

impl<B: Backend> MlpScratch<B> {
    /// Book: W ~ N(0, 0.01²), b = 0.
    fn init(device: &Device<B>) -> Self {
        Self {
            w1: Param::from_tensor(Tensor::random(
                [data::NUM_FEATURES, NUM_HIDDENS],
                Distribution::Normal(0.0, 0.01),
                device,
            )),
            b1: Param::from_tensor(Tensor::zeros([1, NUM_HIDDENS], device)),
            w2: Param::from_tensor(Tensor::random(
                [NUM_HIDDENS, data::NUM_CLASSES],
                Distribution::Normal(0.0, 0.01),
                device,
            )),
            b2: Param::from_tensor(Tensor::zeros([1, data::NUM_CLASSES], device)),
        }
    }
}

impl<B: Backend> ImageClassifier<B> for MlpScratch<B> {
    /// Python (d2l):
    ///   def forward(self, X):
    ///       X = X.reshape((-1, self.num_inputs))
    ///       H = relu(torch.matmul(X, self.W1) + self.b1)
    ///       return torch.matmul(H, self.W2) + self.b2
    ///
    /// Images arrive as (n, 1, 28, 28) — exactly like the book, the flatten
    /// happens here at the top of forward, not in the data pipeline.
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        let n = x.dims()[0];
        let x = x.reshape([n, data::NUM_FEATURES]); // X.reshape((-1, num_inputs))
        let h = relu(x.matmul(self.w1.val()) + self.b1.val()); // (n,256)
        h.matmul(self.w2.val()) + self.b2.val() // logits (n,10)
    }

    /// The SAME cross-entropy as ch44 — with the pieces rearranged so the
    /// mirror is exact:
    ///   ch44:  −log( gather(    softmax(logits), y ) ).mean()
    ///   here:  −     gather( log_softmax(logits), y )  .mean()
    /// (the log moved inside `log_softmax`; the gather-and-negate skeleton is
    /// shared.) Overrides the trait's default `nn.CrossEntropyLoss` with
    /// hand-written math — the "from scratch" part of the loss.
    fn loss(&self, logits: Tensor<B, 2>, y: Tensor<B, 1, Int>) -> Tensor<B, 1> {
        let n = logits.dims()[0] as i32;
        let log_p_true = log_softmax(logits).gather(1, y.reshape([n, 1])); // log ŷ_y
        (-log_p_true).mean()
    }
}

// ── §5.2.2 Concise Implementation ───────────────────────────────────────────
//
// Python (d2l):
//   class MLP(d2l.Classifier):
//       def __init__(self, num_outputs, num_hiddens, lr):
//           super().__init__()
//           self.net = nn.Sequential(nn.Flatten(), nn.LazyLinear(num_hiddens),
//                                    nn.ReLU(), nn.LazyLinear(num_outputs))
//
// A `#[derive(Module)]` struct with two `Linear` fields IS Burn's Sequential
// for this case — the forward() spells out what Sequential chains implicitly.
// Burn 0.21 has no `nn::Flatten` module, so `nn.Flatten()` becomes a reshape
// at the top of forward().

#[derive(Module, Debug)]
struct Mlp<B: Backend> {
    hidden: Linear<B>,
    out: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    fn init(device: &Device<B>) -> Self {
        let init = Initializer::Normal {
            mean: 0.0,
            std: 0.01,
        };
        Self {
            hidden: LinearConfig::new(data::NUM_FEATURES, NUM_HIDDENS)
                .with_initializer(init.clone())
                .init(device),
            out: LinearConfig::new(NUM_HIDDENS, data::NUM_CLASSES)
                .with_initializer(init)
                .init(device),
        }
    }
}

impl<B: Backend> ImageClassifier<B> for Mlp<B> {
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        let n = x.dims()[0];
        let x = x.reshape([n, data::NUM_FEATURES]); // the book's nn.Flatten()
        let h = burn::tensor::activation::relu(self.hidden.forward(x));
        self.out.forward(h) // raw logits, as CrossEntropyLoss expects
    }
    // No `loss` override: the trait default IS the concise cross-entropy.
}

pub fn run() {
    let device = Device::<AdB>::default();

    // §5.1.2 mini-demo: the three activation functions at a few points
    // (the book plots curves; a small table is the terminal equivalent).
    println!("=== §5.1.2 Activation functions ===");
    println!("{:>6} {:>8} {:>8} {:>8}", "x", "relu", "sigmoid", "tanh");
    for &v in &[-2.0f32, -1.0, 0.0, 1.0, 2.0] {
        let x = Tensor::<AdB, 2>::from_floats([[v]], &device);
        let r: f32 = relu(x.clone()).into_scalar();
        let s: f32 = sigmoid(x.clone()).into_scalar();
        let t: f32 = tanh(x).into_scalar();
        println!("{v:>6.1} {r:>8.3} {s:>8.3} {t:>8.3}");
    }

    // Dataset stays on the host; minibatches are uploaded per step (the full
    // training set would be a single 188 MB buffer — over wgpu's limit).
    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    // Python (d2l), for BOTH models below:
    //   trainer = d2l.Trainer(max_epochs=10)
    //   trainer.fit(model, data)
    let trainer = Trainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_lr(LR);

    println!("\n=== §5.2.1 MLP from scratch (784→{NUM_HIDDENS}→10, Fashion-MNIST) ===");
    trainer.fit(MlpScratch::<AdB>::init(&device), &dataset, &device);

    println!("\n=== §5.2.2 MLP concise (same architecture, framework parts) ===");
    trainer.fit(Mlp::<AdB>::init(&device), &dataset, &device);
}

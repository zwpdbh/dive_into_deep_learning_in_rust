//! §4.5 Concise Implementation of Softmax Regression
//! https://d2l.ai/chapter_linear-classification/softmax-regression-concise.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! Same relationship as §3.4 → §3.5: identical math (same data, same
//! softmax+CE, same SGD hyperparameters), but the hand-written parts of §4.4
//! are replaced by framework components:
//!
//!   §4.4 (from scratch)                    §4.5 (concise)
//!   ────────────────────────────────────   ──────────────────────────────────
//!   `w`, `b` raw tensors, manual           `#[derive(Module)]` + `nn::Linear`
//!   require_grad + matmul                  (784 → 10)
//!
//!   hand-written `softmax()` +             the trait's DEFAULT loss:
//!   `cross_entropy()` via gather+log       `burn::nn::loss::CrossEntropyLoss`
//!                                          — takes raw LOGITS and fuses
//!                                          softmax into the loss via the
//!                                          log-sum-exp trick (even more
//!                                          stable than our max-subtraction)
//!
//! Both §4.4 and §4.5 train via the shared `d2l_common::trainer::Trainer`
//! (the d2l.Trainer pattern); the only difference is which pieces of the
//! MODEL are hand-written.
//!
//! ⚠ ONE EASY TRAP: `CrossEntropyLoss` expects LOGITS, not probabilities.
//! Passing already-softmaxed outputs would apply softmax TWICE. That's why
//! `forward` below returns raw logits and softmax never appears at all
//! (argmax is softmax-invariant, so evaluation doesn't need it either).
//!
//! Run with: cargo run -p d2l-cli -- ch45
//! (Backend switch lives in lib.rs: Wgpu/GPU by default, NdArray<f32> for CPU.)

use crate::{AdB, data};
use burn::module::Module;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Tensor};
use d2l_common::trainer::{ImageClassifier, Trainer};

/// Python (d2l):
///   class SoftmaxRegression(d2l.Classifier):
///       def __init__(self, num_outputs, lr):
///           super().__init__()
///           self.net = nn.Sequential(nn.Flatten(), nn.LazyLinear(num_outputs))
///
/// Images arrive as (n, 1, 28, 28) like the book's torchvision pipeline.
/// Burn 0.21 has no `nn::Flatten` module, so the book's `nn.Flatten()` is an
/// explicit `reshape` at the top of forward — and chapter 7's CNNs will
/// consume the 4-D shape directly, no flatten at all.
#[derive(Module, Debug)]
struct SoftmaxRegression<B: Backend> {
    net: Linear<B>,
}

impl<B: Backend> SoftmaxRegression<B> {
    fn init(device: &Device<B>) -> Self {
        Self {
            // Book: `self.net[1].weight.data.normal_(0, 0.01)`.
            net: LinearConfig::new(data::NUM_FEATURES, data::NUM_CLASSES)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.01,
                })
                .init(device),
        }
    }
}

impl<B: Backend> ImageClassifier<B> for SoftmaxRegression<B> {
    /// Returns raw LOGITS (n, 10) — NOT probabilities (see the trap above).
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        // The book's nn.Flatten(): (n, 1, 28, 28) → (n, 784).
        let n = x.dims()[0];
        self.net.forward(x.reshape([n, data::NUM_FEATURES]))
    }
    // No `loss` override: the trait default IS the concise path — Burn's
    // CrossEntropyLoss on logits, i.e. fused softmax + −log p(true class)
    // via log-sum-exp:
    //   CE = −o_y + log Σₖ exp(oₖ)
    // computed as log(Σ exp(oₖ − max)) + max — no exp() of a large positive
    // number ever happens. (§4.4's stability discussion, done for you.)
}

pub fn run() {
    let device = Device::<AdB>::default();
    // Dataset stays on the host; minibatches are uploaded per step (the full
    // training set would be a single 188 MB buffer — over wgpu's limit).
    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    // Python (d2l):
    //   data = d2l.FashionMNIST(batch_size=256)
    //   model = SoftmaxRegression(num_outputs=10, lr=0.1)
    //   trainer = d2l.Trainer(max_epochs=10)
    //   trainer.fit(model, data)
    println!("=== §4.5 Softmax regression, concise (Fashion-MNIST, 784→10) ===");
    let model = SoftmaxRegression::<AdB>::init(&device);
    let trainer = Trainer::new(10).with_batch_size(256).with_lr(0.1);
    trainer.fit(model, &dataset, &device);

    println!("(compare with §4.4's from-scratch run — same model, same result)");
}

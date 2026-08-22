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
//!   hand-written `softmax()` +             `burn::nn::loss::CrossEntropyLoss`
//!   `cross_entropy()` via gather+log       — takes raw LOGITS and fuses
//!                                          softmax into the loss via the
//!                                          log-sum-exp trick (even more
//!                                          stable than our max-subtraction)
//!
//!   manual SGD: inner() → arithmetic       `SgdConfig` + `optim.step()`
//!   → from_inner().require_grad()
//!
//! ⚠ ONE EASY TRAP: `CrossEntropyLoss` expects LOGITS, not probabilities.
//! Passing already-softmaxed outputs would apply softmax TWICE. That's why
//! `forward` below returns raw logits and softmax only appears in reporting.
//!
//! Run with: cargo run -p d2l-cli -- ch45
//! (Backend switch lives in lib.rs: Wgpu/GPU by default, NdArray<f32> for CPU.)

use crate::{AdB, data, dataloader};
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Tensor};

/// Python (d2l):
///   class SoftmaxRegression(d2l.Classifier):
///       def __init__(self, num_outputs, lr):
///           super().__init__()
///           self.net = nn.Sequential(nn.Flatten(), nn.LazyLinear(num_outputs))
///
/// Burn has no `Flatten` here because `data.rs` already flattens to (n, 784)
/// — the flatten step only becomes interesting when a layer NEEDS the spatial
/// shape (chapter 7, CNNs).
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

    /// Returns raw LOGITS (n, 10) — NOT probabilities (see the trap above).
    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.net.forward(x)
    }
}

pub fn run() {
    let device = Device::<AdB>::default();
    // Dataset stays on the host; minibatches are uploaded per step (the full
    // training set would be a single 188 MB buffer — over wgpu's limit).
    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    let mut model = SoftmaxRegression::<AdB>::init(&device);

    // CrossEntropyLossConfig: fused softmax + −log p(true class), mean over
    // the batch. Because it works on logits, it can use log-sum-exp:
    //   CE = −o_y + log Σₖ exp(oₖ)
    // computed as log(Σ exp(oₖ − max)) + max — no exp() of a large positive
    // number ever happens. (§4.4's stability discussion, done for you.)
    let loss_fn = CrossEntropyLossConfig::new().init(&device);

    // Same SGD as the book: lr=0.1, batch 256, 10 epochs.
    let mut optim = SgdConfig::new().init::<AdB, SoftmaxRegression<AdB>>();
    let lr = 0.1;
    let num_epochs = 10;
    let batch_size = 256;

    println!("=== §4.5 Softmax regression, concise (Fashion-MNIST, 784→10) ===");
    for epoch in 0..num_epochs {
        let mut epoch_loss = 0.0f32;
        let mut n_samples = 0usize;

        for host_batch in dataloader::data_iter(
            dataset.train.images.clone(),
            dataset.train.labels.clone(),
            batch_size,
        ) {
            // CPU → GPU upload of this minibatch (PyTorch's `.to(device)`).
            let x = dataloader::to_backend(host_batch.x, &device);
            let y = dataloader::to_backend_int(host_batch.y, &device);

            // Loss straight on logits — no softmax call anywhere in training.
            // (It comes back mean-reduced over the batch.)
            let l = loss_fn.forward(model.forward(x), y);
            epoch_loss += l.clone().into_scalar();
            n_samples += 1;

            // Identical update machinery to §3.5.
            let grads = GradientsParams::from_grads(l.backward(), &model);
            model = optim.step(lr, model, grads);
        }

        println!(
            "epoch {}, train loss {:.4}",
            epoch + 1,
            epoch_loss / n_samples as f32
        );
    }

    // Test accuracy: now we DO turn logits into a prediction — but argmax is
    // softmax-invariant (softmax is monotone), so argmax(logits) suffices.
    // Evaluated in host-side slices, one GPU upload at a time.
    let n = dataset.test.images.dims()[0];
    let mut correct = 0.0f32;
    for start in (0..n).step_by(1000) {
        let len = 1000.min(n - start);
        let x = dataloader::to_backend(dataset.test.images.clone().narrow(0, start, len), &device);
        let y =
            dataloader::to_backend_int(dataset.test.labels.clone().narrow(0, start, len), &device);
        let logits = model.forward(x);
        let bs = logits.dims()[0] as i32;
        let hits: f32 = logits
            .argmax(1)
            .equal(y.reshape([bs, 1]))
            .float()
            .sum()
            .into_scalar();
        correct += hits;
    }
    let acc = correct / n as f32;
    println!("\ntest accuracy: {acc:.3}");
    println!("(compare with §4.4's from-scratch run — same model, same result)");
}

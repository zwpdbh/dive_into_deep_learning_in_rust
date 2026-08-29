//! §4.4 Softmax Regression Implementation from Scratch
//! https://d2l.ai/chapter_linear-classification/softmax-regression-scratch.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! The classification counterpart of §3.4: build the MODEL by hand on raw
//! tensors + autodiff — no `burn::nn` layers, no library loss. The
//! regression→classification deltas vs §3.4 are exactly three:
//!
//!   1. OUTPUT LAYER: one score ("logit") per class → W is (784, 10),
//!      b is (1, 10) instead of a single number.
//!   2. SOFTMAX: squash logits into a probability distribution:
//!      ŷⱼ = exp(oⱼ) / Σₖ exp(oₖ)
//!   3. LOSS: cross-entropy — minus-log-probability of the TRUE class:
//!      l = −log ŷ_y        (picking row i's entry at column yᵢ)
//!
//! The TRAINING loop, though, is no longer written here: like the book, whose
//! §4.4 code is just a model class plus
//!   trainer = d2l.Trainer(max_epochs=10)
//!   trainer.fit(model, data)
//! we hand the model to the shared `d2l_common::trainer::Trainer` (SGD
//! included). The fully manual step (`from_inner(…).require_grad()`) was
//! §3.4's lesson — see ch34.
//!
//! Run with: cargo run -p d2l-cli -- ch44
//! (Backend switch lives in lib.rs: Wgpu/GPU by default, NdArray<f32> for CPU.)

use crate::{AdB, data};
use burn::module::{Module, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Distribution, Int, Tensor};
use d2l_common::trainer::{ImageClassifier, Trainer};

/// §4.4.1 The Softmax — from raw scores to probabilities.
///
/// Python (d2l, naive version):
///   def softmax(X):
///       X_exp = torch.exp(X)
///       return X_exp / X_exp.sum(1, keepdims=True)
///
/// We write the NUMERICALLY STABLE version directly: subtract each row's max
/// before exp(). Since softmax(x − c) = softmax(x) for any constant c, this
/// changes nothing mathematically but prevents exp() from overflowing to inf
/// (the book derives this in §4.4.2 "Log-Sum-Exp trick" — exp(50) is already
/// 5e21; exp of a large raw logit would overflow f32 at ~88).
fn softmax<B: Backend>(logits: Tensor<B, 2>) -> Tensor<B, 2> {
    let row_max = logits.clone().max_dim(1); // (n, 1)
    let shifted = logits - row_max; // broadcast: (n,10) − (n,1)
    let exp = shifted.exp();
    exp.clone() / exp.sum_dim(1) // broadcast: (n,10) ÷ (n,1)
}

/// §4.4.3 The cross-entropy loss, per sample:  −log ŷ_y
///
/// Python (d2l):  return -torch.log(y_hat[list(range(len(y_hat))), y])
///
/// The indexing idiom differs by framework:
///   PyTorch pairs two index lists → picks ŷ[i, yᵢ] elementwise.
///   Burn's `gather(dim=1, idx)` does the same: idx shape (n,1) with the
///   column index (the true class) per row → result (n,1).
fn cross_entropy<B: Backend>(y_hat: Tensor<B, 2>, y: Tensor<B, 1, Int>) -> Tensor<B, 2> {
    let n = y_hat.dims()[0];
    //     y_hat:                          y (as (3,1)):     result:
    // [ 0.1  0.7  0.2 ]               [ 1 ]             [ 0.7 ]   ← row 0, column 1
    // [ 0.8  0.1  0.1 ]      gather   [ 0 ]      →      [ 0.8 ]   ← row 1, column 0
    // [ 0.2  0.3  0.5 ]               [ 2 ]             [ 0.5 ]   ← row 2, column 2
    let p_true = y_hat.gather(1, y.reshape([n as i32, 1])); // ŷ[i, yᵢ], shape (n,1)
    -p_true.log()
}

/// Python (d2l):
///   class SoftmaxRegressionScratch(d2l.Classifier):
///       def __init__(self, num_inputs, num_outputs, lr, sigma=0.01):
///           super().__init__()
///           self.W = nn.Parameter(torch.randn(num_inputs, num_outputs) * sigma)
///           self.b = nn.Parameter(torch.zeros(num_outputs))
///
/// `Param<Tensor>` is Burn's `nn.Parameter`: raw tensors WE create and wire up
/// (no nn::Linear), registered as a `Module` so the trainer's SGD can find and
/// update them. `Param::from_tensor` marks each as an autodiff leaf (the
/// manual `.require_grad()` of §3.4) automatically.
#[derive(Module, Debug)]
struct SoftmaxRegressionScratch<B: Backend> {
    w: Param<Tensor<B, 2>>, // (784, 10)
    b: Param<Tensor<B, 2>>, // (1, 10)
}

impl<B: Backend> SoftmaxRegressionScratch<B> {
    fn new(num_inputs: usize, num_outputs: usize, device: &Device<B>) -> Self {
        Self {
            w: Param::from_tensor(Tensor::random(
                [num_inputs, num_outputs],
                Distribution::Normal(0.0, 0.01),
                device,
            )),
            b: Param::from_tensor(Tensor::zeros([1, num_outputs], device)),
        }
    }
}

impl<B: Backend> ImageClassifier<B> for SoftmaxRegressionScratch<B> {
    /// Python (d2l):
    ///   def forward(self, X):
    ///       return softmax(torch.matmul(X.reshape((-1, self.W.shape[0])), self.W) + self.b)
    ///
    /// Images arrive as (n, 1, 28, 28) — the flatten the book does inside
    /// `forward` is this reshape. (Chapter 7's CNNs will consume the 4-D
    /// shape directly and skip this step.) Note: this model returns
    /// PROBABILITIES, not logits — argmax (hence accuracy) is unaffected,
    /// and the loss below expects probabilities, exactly like the book.
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        let n = x.dims()[0];
        let x = x.reshape([n, data::NUM_FEATURES]); // X.reshape((-1, num_inputs))
        softmax(x.matmul(self.w.val()) + self.b.val()) // b is (1,10), broadcasts
    }

    /// Hand-written cross-entropy on the probabilities from `forward`
    /// (overrides the trait's default `nn.CrossEntropyLoss`-on-logits).
    fn loss(&self, y_hat: Tensor<B, 2>, y: Tensor<B, 1, Int>) -> Tensor<B, 1> {
        cross_entropy(y_hat, y).mean()
    }
}

pub fn run() {
    let device = Device::<AdB>::default();
    // Dataset stays on the host; minibatches are uploaded to the GPU per step
    // (the full training set would be a single 188 MB buffer — over wgpu's
    // per-buffer limit).
    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    // Python (d2l):
    //   data = d2l.FashionMNIST(batch_size=256)
    //   model = SoftmaxRegressionScratch(num_inputs=784, num_outputs=10, lr=0.1)
    //   trainer = d2l.Trainer(max_epochs=10)
    //   trainer.fit(model, data)
    println!("=== §4.4 Softmax regression from scratch (Fashion-MNIST, 784→10) ===");
    let model =
        SoftmaxRegressionScratch::<AdB>::new(data::NUM_FEATURES, data::NUM_CLASSES, &device);
    let trainer = Trainer::new(10).with_batch_size(256).with_lr(0.1);
    trainer.fit(model, &dataset, &device);
}

//! §8.5 Batch Normalization
//! https://d2l.ai/chapter_convolutional-modern/batch-norm.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! As earlier layers update during training, the DISTRIBUTION of each later
//! layer's inputs keeps shifting, forcing small learning rates and careful
//! init. BatchNorm pins each layer's input distribution by normalizing over
//! the minibatch, then re-adding a learnable scale γ and shift β:
//!
//!   x̂ = (x − μ_batch) / √(σ²_batch + ε),    y = γ·x̂ + β
//!
//! For conv nets, μ and σ are computed per channel over (batch × h × w).
//! Two modes: TRAINING uses batch statistics (and updates running averages);
//! INFERENCE uses the frozen running averages.
//!
//! This file has both of the book's versions:
//!   1. `batch_norm_scratch` — the book's from-scratch batch_norm(), §8.5.2
//!   2. `LeNetBn` — the book's concise LeNet with nn.BatchNorm layers, §8.5.3
//!
//! ⚠ BURN GOTCHA (worth your attention): Burn's `BatchNorm` picks train vs
//! inference mode from `B::ad_enabled(device)` — NOT from a module flag. On
//! the `Autodiff` backend it ALWAYS uses batch stats, even inside the
//! trainer's per-epoch accuracy eval. The idiomatic fix for a real eval is
//! `model.valid()`, which converts the module to the inner (autodiff-OFF)
//! backend — then BatchNorm uses its running stats. See the end of `run()`.
//!
//! Run with: cargo run -p d2l-cli -- ch85

use crate::{AdB, B};
use burn::module::{AutodiffModule, Module};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::norm::{BatchNorm, BatchNormConfig};
use burn::nn::pool::{AvgPool2d, AvgPool2dConfig};
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Tensor};
use d2l_common::fashion_mnist as data;
use d2l_common::trainer::{ImageClassifier, Trainer};

// Hyperparameters — the book's values. Note lr=1.0: 10× LeNet's lr — that
// is the §8.5 punchline: with BN you can crank the learning rate.
const NUM_EPOCHS: usize = 10;
const BATCH_SIZE: usize = 256;
const LR: f64 = 1.0;
const EPS: f64 = 1e-5;
const MOMENTUM: f64 = 0.1; // running-stat update: run ← 0.9·run + 0.1·batch

// ── §8.5.2 BatchNorm from scratch ───────────────────────────────────────────

/// Python (d2l):
///   def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum):
///       if not torch.is_grad_enabled():            # inference
///           X_hat = (X - moving_mean) / torch.sqrt(moving_var + eps)
///       else:                                      # training, 4D conv case
///           mean = X.mean(dim=(0, 2, 3), keepdim=True)
///           var = ((X - mean) ** 2).mean(dim=(0, 2, 3), keepdim=True)
///           X_hat = (X - mean) / torch.sqrt(var + eps)
///           moving_mean = (1.0 - momentum) * moving_mean + momentum * mean
///           moving_var  = (1.0 - momentum) * moving_var  + momentum * var
///       return gamma * X_hat + beta, moving_mean, moving_var
///
/// Ours takes tensors of shape (n, C, h, w) with γ, β, and running stats of
/// shape (C,), and returns (y, updated_mean, updated_var). The book's
/// `torch.is_grad_enabled()` becomes an explicit `training` bool.
fn batch_norm_scratch<B: Backend>(
    x: Tensor<B, 4>,
    gamma: Tensor<B, 1>,
    beta: Tensor<B, 1>,
    moving_mean: Tensor<B, 1>,
    moving_var: Tensor<B, 1>,
    training: bool,
) -> (Tensor<B, 4>, Tensor<B, 1>, Tensor<B, 1>) {
    let c = x.dims()[1];
    // (C,) → (1,C,1,1) so it broadcasts over (n, h, w).
    let to4d = |t: Tensor<B, 1>| t.reshape([1, c, 1, 1]);

    if !training {
        // Inference: frozen running statistics.
        let x_hat = (x - to4d(moving_mean.clone())) / (to4d(moving_var.clone()) + EPS).sqrt();
        let y = to4d(gamma) * x_hat + to4d(beta);
        return (y, moving_mean, moving_var);
    }

    // Training: batch statistics, per channel, over (n, h, w).
    let mean = x.clone().mean_dim(0).mean_dim(2).mean_dim(3); // (1,C,1,1)
    let d = x - mean.clone();
    let var = (d.clone() * d.clone()).mean_dim(0).mean_dim(2).mean_dim(3); // (1,C,1,1), biased
    let x_hat = d / (var.clone() + EPS).sqrt();
    let y = to4d(gamma) * x_hat + to4d(beta);

    // Running-stat update (PyTorch's momentum convention).
    let new_mean = moving_mean * (1.0 - MOMENTUM) + mean.reshape([c]) * MOMENTUM;
    let new_var = moving_var * (1.0 - MOMENTUM) + var.reshape([c]) * MOMENTUM;
    (y, new_mean, new_var)
}

/// The book's sanity check, 4D-ified: one sample, two channels of [[1,2],[3,4]]
/// and [[5,6],[7,8]]. Per channel: μ = 2.5 / 6.5, σ² = 1.25, so with γ=1, β=0
/// every channel normalizes to ±(1.5, 0.5)/√1.25001 ≈ ±(1.3416, 0.4472) —
/// identical NORMALIZED values for both channels, different raw values.
fn scratch_demo(device: &Device<AdB>) {
    let x = Tensor::<AdB, 4>::from_floats([[[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]]], device);
    let gamma = Tensor::<AdB, 1>::ones([2], device);
    let beta = Tensor::<AdB, 1>::zeros([2], device);
    let moving_mean = Tensor::<AdB, 1>::zeros([2], device);
    let moving_var = Tensor::<AdB, 1>::ones([2], device);

    let (y, new_mean, new_var) = batch_norm_scratch(
        x.clone(),
        gamma.clone(),
        beta.clone(),
        moving_mean,
        moving_var,
        true,
    );
    println!("training mode — normalized output:\n{y}");
    println!("expected per channel ≈ [-1.3416, -0.4472, 0.4472, 1.3416]");
    println!("updated running mean (0.9·0 + 0.1·[2.5,6.5] = [0.25, 0.65]):\n{new_mean}");
    println!("updated running var  (0.9·1 + 0.1·1.25   = [1.025, 1.025]):\n{new_var}");

    // Inference with the fresh running stats: y = (x − 0.25)/√(1.025+ε) etc.
    let (y_eval, _, _) = batch_norm_scratch(x, gamma, beta, new_mean, new_var, false);
    println!("inference mode — uses the running stats, not batch stats:\n{y_eval}");
}

// ── §8.5.3 Concise: LeNet + nn.BatchNorm ────────────────────────────────────

/// Python (d2l):
///   nn.LazyConv2d(6, kernel_size=5), nn.LazyBatchNorm2d(), nn.Sigmoid(),
///   nn.AvgPool2d(kernel_size=2, stride=2),
///   nn.LazyConv2d(16, kernel_size=5), nn.LazyBatchNorm2d(), nn.Sigmoid(),
///   nn.AvgPool2d(kernel_size=2, stride=2), nn.Flatten(),
///   nn.LazyLinear(120), nn.LazyBatchNorm1d(), nn.Sigmoid(),
///   nn.LazyLinear(84), nn.LazyBatchNorm1d(), nn.Sigmoid(),
///   nn.LazyLinear(num_classes)
///
/// BN goes AFTER the affine transform (conv/linear), BEFORE the activation.
/// Note conv1 has NO padding here (unlike ch76), so 28→24→12→8→4 and the
/// flatten is 16·4·4 = 256.
#[derive(Module, Debug)]
struct LeNetBn<B: Backend> {
    conv1: Conv2d<B>,
    bn1: BatchNorm<B>,
    pool1: AvgPool2d,
    conv2: Conv2d<B>,
    bn2: BatchNorm<B>,
    pool2: AvgPool2d,
    fc1: Linear<B>, // 256→120
    bn3: BatchNorm<B>,
    fc2: Linear<B>, // 120→84
    bn4: BatchNorm<B>,
    fc3: Linear<B>, // 84→10
}

impl<B: Backend> LeNetBn<B> {
    fn init(device: &Device<B>) -> Self {
        let xavier = || Initializer::XavierUniform { gain: 1.0 };
        let pool = || AvgPool2dConfig::new([2, 2]).with_strides([2, 2]).init();
        Self {
            conv1: Conv2dConfig::new([1, 6], [5, 5])
                .with_initializer(xavier())
                .init(device),
            bn1: BatchNormConfig::new(6).init(device),
            pool1: pool(),
            conv2: Conv2dConfig::new([6, 16], [5, 5])
                .with_initializer(xavier())
                .init(device),
            bn2: BatchNormConfig::new(16).init(device),
            pool2: pool(),
            fc1: LinearConfig::new(16 * 4 * 4, 120)
                .with_initializer(xavier())
                .init(device),
            bn3: BatchNormConfig::new(120).init(device), // Burn's BN takes any rank ≥ 2
            fc2: LinearConfig::new(120, 84)
                .with_initializer(xavier())
                .init(device),
            bn4: BatchNormConfig::new(84).init(device),
            fc3: LinearConfig::new(84, data::NUM_CLASSES)
                .with_initializer(xavier())
                .init(device),
        }
    }
}

impl<B: Backend> ImageClassifier<B> for LeNetBn<B> {
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        let x = self
            .pool1
            .forward(sigmoid(self.bn1.forward(self.conv1.forward(x))));
        let x = self
            .pool2
            .forward(sigmoid(self.bn2.forward(self.conv2.forward(x))));
        let n = x.dims()[0];
        let x = x.reshape([n, 16 * 4 * 4]);
        let x = sigmoid(self.bn3.forward(self.fc1.forward(x)));
        let x = sigmoid(self.bn4.forward(self.fc2.forward(x)));
        self.fc3.forward(x)
    }
    // No forward_train override needed: Burn's BatchNorm selects train mode
    // itself (on the autodiff backend) — the opposite split from dropout.
}

pub fn run() {
    let device = Device::<AdB>::default();

    println!("=== §8.5.2 batch_norm from scratch (1 sample, 2 channels, 2×2) ===");
    scratch_demo(&device);

    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    println!(
        "\n=== §8.5.3 LeNet+BatchNorm on Fashion-MNIST (SGD lr={LR} — 10× ch76's! batch {BATCH_SIZE}, {NUM_EPOCHS} epochs) ==="
    );
    let trainer = Trainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_lr(LR);
    let model = trainer.fit(LeNetBn::<AdB>::init(&device), &dataset, &device);

    // The per-epoch accuracies above ran on the Autodiff backend, where
    // Burn's BatchNorm uses BATCH statistics (train mode) even for eval —
    // see the module docs. The idiomatic real eval: `valid()` converts the
    // module to the inner autodiff-OFF backend, so BN uses its learned
    // running stats (and Dropout would turn off — same dispatch).
    println!("\n=== Final eval after model.valid() (BatchNorm on running stats) ===");
    let model = model.valid();
    let acc = Trainer::accuracy(&model, &dataset.test, &Device::<B>::default());
    println!("test acc (running-stats BN): {acc:.3}");

    println!("\nCompare with ch76 (same LeNet skeleton, no BN, lr=0.1): BN lets you");
    println!("train at lr=1.0 and typically converge faster + higher.");
}

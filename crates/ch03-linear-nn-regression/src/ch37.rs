//! §3.7 Weight Decay
//! https://d2l.ai/chapter_linear-regression/weight-decay.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! §3.6 explained *generalization* in theory: with few training samples and a
//! high-capacity model, training loss → 0 while test loss stays high
//! (overfitting). §3.7 shows the most common remedy: **weight decay** — adding
//! an L2 penalty on the weights to the loss, pushing them toward zero:
//!
//!   L(w, b)  →  L(w, b) + (λ/2)·‖w‖²
//!
//! The gradient of the penalty is λ·w, so each SGD update becomes
//!   w ← (1 − ηλ)·w − η·∇L        ("decay" toward 0 + the usual step)
//!
//! THE SETUP that makes overfitting visible (same as the book):
//!   * 200 input features, true w = 0.01·ones(200), b = 0.05
//!   * only 20 TRAINING samples (but 100 test samples)
//!   * with λ = 0 the model memorizes the 20 points (train loss → 0,
//!     test loss stays large, ‖w‖ grows);
//!   * with λ = 3 the weights stay small and test loss drops.
//!
//! We do it BOTH ways:
//!   1. FROM SCRATCH (like §3.4): add the penalty to the loss by hand.
//!   2. CONCISE (like §3.5): Burn's `SgdConfig::with_weight_decay`, where the
//!      decay is applied inside the optimizer to the gradient directly.
//!      (One subtle difference: optimizer-level decay applies to ALL
//!      parameters including the bias; the hand-written version, like the
//!      book's, only penalizes w.)
//!
//! Run with: cargo run -p d2l-cli -- ch37
//! (Backend switch lives in lib.rs: Wgpu/GPU by default, NdArray<f32> for CPU.)

use crate::{AdB, data, dataloader};
use burn::module::Module;
use burn::nn::loss::{MseLoss, Reduction};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{GradientsParams, Optimizer, SgdConfig, decay::WeightDecayConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Tensor};

// ── The dataset (book's §3.7 setup) ─────────────────────────────────────────
const NUM_FEATURES: usize = 200;
const NUM_TRAIN: usize = 20; // deliberately tiny → overfitting is easy
const NUM_TEST: usize = 100;
const BATCH_SIZE: usize = 1; // batch of 1, like the book, so SGD is very noisy

/// Builds the book's dataset: y = X·(0.01·1) + 0.05 + ε, ε ~ N(0, 0.01²),
/// then splits off the first 20 rows as the training set.
fn make_dataset(device: &Device<AdB>) -> (Data<AdB>, Data<AdB>) {
    let w = vec![0.01f32; NUM_FEATURES];
    let d = data::generate::<AdB>(&w, 0.05, NUM_TRAIN + NUM_TEST, 0.01, device);

    // `narrow(dim, start, len)` = Python's row slicing `X[:20]` / `X[20:]`.
    let train = Data {
        x: d.x.clone().narrow(0, 0, NUM_TRAIN),
        y: d.y.clone().narrow(0, 0, NUM_TRAIN),
    };
    let test = Data {
        x: d.x.narrow(0, NUM_TRAIN, NUM_TEST),
        y: d.y.narrow(0, NUM_TRAIN, NUM_TEST),
    };
    (train, test)
}

/// Just an (x, y) pair — either the train or the test split.
struct Data<B: Backend> {
    x: Tensor<B, 2>,
    y: Tensor<B, 2>,
}

/// L2 penalty from the book:  `def l2_penalty(w): return (w**2).sum() / 2`
fn l2_penalty(w: Tensor<AdB, 2>) -> Tensor<AdB, 1> {
    w.powf_scalar(2.0).sum() / 2.0
}

/// Plain L2 norm ‖w‖ (for reporting — the book prints this each run).
fn w_norm(w: Tensor<AdB, 2>) -> f32 {
    let s: f32 = w.powf_scalar(2.0).sum().into_scalar();
    s.sqrt()
}

// ── §3.7.3 Implementation from Scratch ──────────────────────────────────────
//
// Python (d2l):
//   def training_step(self, batch):
//       l = self.loss(self(batch[0]), batch[1])
//       return l + self.lambd * l2_penalty(self.w)
//
// Only the LOSS changes vs §3.4 — model, SGD step, and loop are the same.
fn train_scratch(lambd: f32, train: &Data<AdB>, test: &Data<AdB>, device: &Device<AdB>) {
    // §3.7 inits w ~ N(0, 1) (large on purpose, so decay has visible work to do).
    let mut w = Tensor::<AdB, 2>::random(
        [NUM_FEATURES, 1],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        device,
    )
    .require_grad();
    let mut b = Tensor::<AdB, 1>::zeros([1], device).require_grad();

    let lr = 0.003;
    let num_epochs = 100;

    for _epoch in 0..num_epochs {
        for batch in dataloader::data_iter(train.x.clone(), train.y.clone(), BATCH_SIZE) {
            // Mean over the batch (batch_size = 1 ⇒ same as the book's sum).
            let mse = ((batch.x.matmul(w.clone()) + b.clone().reshape([1, 1])) - batch.y)
                .powf_scalar(2.0)
                .mean();

            // ★ THE ONE NEW LINE: add (λ/2)·‖w‖² to the loss. Autodiff then
            //   hands us ∂/∂w = ∇MSE + λ·w for free — no optimizer change.
            let l = mse + l2_penalty(w.clone()).mul_scalar(lambd);

            let grads = l.backward();
            let w_grad = w.grad(&grads).expect("w requires grad");
            let b_grad = b.grad(&grads).expect("b requires grad");

            // Same manual SGD step as §3.4 (loss is already mean-reduced).
            w = Tensor::from_inner(w.inner() - w_grad.mul_scalar(lr)).require_grad();
            b = Tensor::from_inner(b.inner() - b_grad.mul_scalar(lr)).require_grad();
        }
    }

    let train_l = mse(&train.x, &train.y, w.clone(), b.clone());
    let test_l = mse(&test.x, &test.y, w.clone(), b.clone());
    println!(
        "scratch  λ={lambd:<3}  train loss {train_l:.6}  test loss {test_l:.6}  L2 norm of w {:.4}",
        w_norm(w)
    );
}

/// MSE helper for reporting (scratch path, where w/b are raw tensors).
fn mse(x: &Tensor<AdB, 2>, y: &Tensor<AdB, 2>, w: Tensor<AdB, 2>, b: Tensor<AdB, 1>) -> f32 {
    (x.clone().matmul(w) + b.reshape([1, 1]) - y.clone())
        .powf_scalar(2.0)
        .mean()
        .into_scalar()
}

// ── §3.7.4 Concise Implementation ───────────────────────────────────────────
//
// Python (d2l):
//   def configure_optimizers(self):
//       return torch.optim.SGD(self.parameters(), lr=self.lr,
//                              weight_decay=self.wd)
//
// The framework moves the penalty INTO the optimizer: instead of changing
// the loss, SGD adds `wd·param` to each gradient before stepping.

/// Same tiny model as §3.5: one fully-connected layer.
#[derive(Module, Debug)]
struct LinearRegression<B: Backend> {
    net: Linear<B>,
}

impl<B: Backend> LinearRegression<B> {
    fn init(device: &Device<B>) -> Self {
        Self {
            // Burn's default init (KaimingUniform) — like PyTorch's default in
            // the book's concise version — keeps initial outputs small enough
            // that lr=0.01 doesn't diverge (std=1.0 across 200 inputs did!).
            net: LinearConfig::new(NUM_FEATURES, 1).init(device),
        }
    }

    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.net.forward(x)
    }
}

fn train_concise(wd: f32, train: &Data<AdB>, test: &Data<AdB>, device: &Device<AdB>) {
    let mut model = LinearRegression::<AdB>::init(device);
    let loss_fn = MseLoss::new();

    // ★ THE ONE NEW LINE: hand the decay coefficient to SGD.
    //   wd = 0  → plain SGD, identical to §3.5.
    //   wd > 0  → every gradient becomes  grad + wd·param  before the step,
    //             which shrinks the weights toward zero each update.
    //   (This is the form you'll see in real Burn/PyTorch training configs.)
    let mut optim = if wd > 0.0 {
        SgdConfig::new()
            .with_weight_decay(Some(WeightDecayConfig::new(wd)))
            .init::<AdB, LinearRegression<AdB>>()
    } else {
        SgdConfig::new().init::<AdB, LinearRegression<AdB>>()
    };

    // Same lr as the book (0.003): with batch_size=1 and 200 features,
    // SGD on a single sample is only stable for lr < 1/‖x‖² ≈ 1/200 —
    // lr=0.01 actually diverges (I verified: loss hits 1e12 by epoch 10!).
    let lr = 0.003;
    let num_epochs = 100;

    for _epoch in 0..num_epochs {
        for batch in dataloader::data_iter(train.x.clone(), train.y.clone(), BATCH_SIZE) {
            // Note: the LOSS IS UNCHANGED here — the decay lives in the optimizer.
            let l = loss_fn.forward(model.forward(batch.x), batch.y, Reduction::Mean);
            let grads = GradientsParams::from_grads(l.backward(), &model);
            model = optim.step(lr, model, grads);
        }
    }

    let train_l: f32 = loss_fn
        .forward(
            model.forward(train.x.clone()),
            train.y.clone(),
            Reduction::Mean,
        )
        .into_scalar();
    let test_l: f32 = loss_fn
        .forward(
            model.forward(test.x.clone()),
            test.y.clone(),
            Reduction::Mean,
        )
        .into_scalar();
    println!(
        "concise  wd={wd:<3}  train loss {train_l:.6}  test loss {test_l:.6}  L2 norm of w {:.4}",
        w_norm(model.net.weight.val())
    );
}

pub fn run() {
    let device = Device::<AdB>::default();

    println!(
        "=== §3.7 Weight decay: {NUM_TRAIN} train / {NUM_TEST} test samples, {NUM_FEATURES} features ==="
    );
    let (train, test) = make_dataset(&device);

    // The book runs each variant twice: without regularization and with.
    train_scratch(0.0, &train, &test, &device); // overfits: test loss ≫ train loss
    train_scratch(3.0, &train, &test, &device); // weights stay small, test loss drops
    train_concise(0.0, &train, &test, &device);
    train_concise(3.0, &train, &test, &device);

    println!("\nWhat to look for: with λ=0 the 20 train points are memorized");
    println!("(train loss ≪ test loss, large ‖w‖); with λ=3 the weight norm");
    println!("stays small and the train/test gap nearly disappears.");
}

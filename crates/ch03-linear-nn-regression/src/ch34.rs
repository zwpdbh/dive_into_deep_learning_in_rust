//! §3.4 Linear Regression Implementation from Scratch
//! https://d2l.ai/chapter_linear-regression/linear-regression-scratch.html
//!
//! We write the model, loss, and optimizer BY HAND — no `burn::nn` layers,
//! no `burn::optim`. Burn provides only tensors + autodiff (`backward()`).
//! §3.5 will redo all of this the concise way with framework components.
//!
//! Run with: cargo run -p d2l-cli -- ch34

use crate::{AdB, data, dataloader};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{Device, Distribution, Tensor};

/// Training needs gradients, so we use the chapter's autodiff-wrapped
/// backend `AdB` (defined in lib.rs — GPU by default). Data generation and
/// iteration from §3.3 work on any backend, so they are reused as-is.
///
/// `param.grad()` returns a tensor on the INNER backend (autodiff stripped),
/// which is NdArray<f32> on CPU and Wgpu on GPU — name it once here.
type InnerB = <AdB as AutodiffBackend>::InnerBackend;

/// §3.4.2 Defining the Model — y_hat = X·w + b
///
/// Python (d2l): `return torch.matmul(X, w) + b`
fn linreg(x: Tensor<AdB, 2>, w: Tensor<AdB, 2>, b: Tensor<AdB, 2>) -> Tensor<AdB, 2> {
    // b is (1, 1) and broadcasts across all n rows. (Burn requires matching
    // ranks for `+` and broadcasts along size-1 dims; PyTorch also broadcasts
    // across ranks, which is why the book can keep b as a plain scalar.)
    x.matmul(w) + b
}

/// §3.4.3 Defining the Loss Function — squared error / 2, per sample
///
/// Python (d2l): `return (y_hat - y.reshape(y_hat.shape)) ** 2 / 2`
fn squared_loss(y_hat: Tensor<AdB, 2>, y: Tensor<AdB, 2>) -> Tensor<AdB, 2> {
    (y_hat - y).powf_scalar(2.0) / 2.0 // shape stays (n, 1): one loss per sample
}

/// §3.4.4 Defining the Optimization Algorithm — one SGD step:
///   param -= lr * grad / batch_size
///
/// Python (d2l) does this inside `with torch.no_grad():` so the update itself
/// is not tracked by autodiff. The Burn equivalent: `param.grad()` returns a
/// PLAIN (inner-backend) tensor with no graph, and we do the arithmetic on
/// plain tensors too (via `.inner()`), then wrap the result back into an
/// autodiff leaf with `from_inner(..).require_grad()` for the next iteration.
fn sgd_step<const D: usize>(
    param: Tensor<AdB, D>,
    grad: Tensor<InnerB, D>,
    lr: f64,
    batch_size: usize,
) -> Tensor<AdB, D> {
    let step = lr / batch_size as f64; // loss below is a SUM, so normalize by batch size
    let updated = param.inner() - grad.mul_scalar(step);
    Tensor::<AdB, D>::from_inner(updated).require_grad()
}

pub fn run() {
    // Because Device doesn't belong to AdB itself — it belongs to the trait Backend
    // Read it as: "AdB, viewed as a Backend trait— give me its Device."
    let device = Device::<AdB>::default();

    // Same synthetic data as §3.3: y = X·[2, -3.4] + 4.2 + noise.
    let true_w = [2.0, -3.4];
    let true_b = 4.2;
    let dataset = data::generate::<AdB>(&true_w, true_b, 1000, 0.01, &device);

    // ── §3.4.1 Initializing Model Parameters ─────────────────────────────────
    // Python (d2l):
    //   w = torch.normal(0, 0.01, size=(2, 1), requires_grad=True)
    //   b = torch.zeros(1, requires_grad=True)
    // b is kept rank-2 (1, 1) — the same style as §4.4's (1, num_outputs).
    let mut w =
        Tensor::<AdB, 2>::random([2, 1], Distribution::Normal(0.0, 0.01), &device).require_grad();
    let mut b = Tensor::<AdB, 2>::zeros([1, 1], &device).require_grad();

    // Hyperparameters (same values as the book).
    let lr = 0.03;
    let num_epochs = 3;
    let batch_size = 10;

    // ── §3.4.5 Training ──────────────────────────────────────────────────────
    println!("=== §3.4 Training from scratch ===");
    for epoch in 0..num_epochs {
        for batch in dataloader::data_iter(dataset.x.clone(), dataset.y.clone(), batch_size) {
            let l = squared_loss(linreg(batch.x, w.clone(), b.clone()), batch.y);

            // Python (d2l): l.sum().backward()  — autodiff computes ∂l/∂w, ∂l/∂b
            let grads = l.sum().backward();
            let w_grad = w.grad(&grads).expect("w requires grad");
            let b_grad = b.grad(&grads).expect("b requires grad");

            // Python (d2l): sgd([w, b], lr, batch_size)
            w = sgd_step(w, w_grad, lr, batch_size);
            b = sgd_step(b, b_grad, lr, batch_size);
        }

        // Book's epoch-end report: mean loss over the full dataset.
        let train_l = squared_loss(
            linreg(dataset.x.clone(), w.clone(), b.clone()),
            dataset.y.clone(),
        );
        let mean_l: f32 = train_l.mean().into_scalar();
        println!("epoch {}, loss {mean_l:.6}", epoch + 1);
    }

    // ── Book's closing check: did we recover the ground truth? ───────────────
    // (This is why we generated synthetic data with known w and b in §3.3.)
    println!("\nestimated w:\n{w}");
    println!("true w:\n{}", dataset.true_w);
    println!("estimated b: {b}   (true b = {true_b})");
}

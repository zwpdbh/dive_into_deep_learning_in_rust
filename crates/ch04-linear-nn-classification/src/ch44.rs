//! §4.4 Softmax Regression Implementation from Scratch
//! https://d2l.ai/chapter_linear-classification/softmax-regression-scratch.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! The classification counterpart of §3.4: build EVERYTHING by hand on raw
//! tensors + autodiff — no `burn::nn` layers, no `burn::optim`, no library
//! loss. The regression→classification deltas vs §3.4 are exactly three:
//!
//!   1. OUTPUT LAYER: one score ("logit") per class → W is (784, 10),
//!      b is (1, 10) instead of a single number.
//!   2. SOFTMAX: squash logits into a probability distribution:
//!      ŷⱼ = exp(oⱼ) / Σₖ exp(oₖ)
//!   3. LOSS: cross-entropy — minus-log-probability of the TRUE class:
//!      l = −log ŷ_y        (picking row i's entry at column yᵢ)
//!
//! The training loop itself — forward → loss → backward → SGD step — is
//! byte-for-byte the §3.4 pattern. That's the point: the machinery carries
//! over, only the model/loss change.
//!
//! Run with: cargo run -p d2l-cli -- ch44
//! (Backend switch lives in lib.rs: Wgpu/GPU by default, NdArray<f32> for CPU.)

use crate::{AdB, data, dataloader};
use burn::tensor::{Device, Distribution, Int, Tensor};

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
fn softmax(logits: Tensor<AdB, 2>) -> Tensor<AdB, 2> {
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
fn cross_entropy(y_hat: Tensor<AdB, 2>, y: Tensor<AdB, 1, Int>) -> Tensor<AdB, 2> {
    let n = y_hat.dims()[0];
    let p_true = y_hat.gather(1, y.reshape([n as i32, 1])); // ŷ[i, yᵢ], shape (n,1)
    -p_true.log()
}

/// The model: flatten → affine → softmax.
///
/// Python (d2l):  return softmax(torch.matmul(X.reshape((-1, W.shape[0])), W) + b)
///
/// Images arrive as (n, 1, 28, 28) — the flatten the book does inside
/// `forward` is this reshape. (Chapter 7's CNNs will consume the 4-D
/// shape directly and skip this step.)
fn softmax_regression(x: Tensor<AdB, 4>, w: Tensor<AdB, 2>, b: Tensor<AdB, 2>) -> Tensor<AdB, 2> {
    let n = x.dims()[0];
    let x = x.reshape([n, data::NUM_FEATURES]); // X.reshape((-1, num_inputs))
    softmax(x.matmul(w) + b) // b is (1,10) and broadcasts across rows
}

/// Accuracy = fraction of samples where argmax(ŷ) equals the true label.
///
/// Python (d2l):  (y_hat.argmax(axis=1) == y).float().mean().item()
fn accuracy(y_hat: Tensor<AdB, 2>, y: Tensor<AdB, 1, Int>) -> f32 {
    let n = y_hat.dims()[0] as i32;
    y_hat
        .argmax(1) // predicted class, shape (n,1)
        .equal(y.reshape([n, 1]))
        .float()
        .mean()
        .into_scalar()
}

pub fn run() {
    let device = Device::<AdB>::default();
    // Dataset stays on the host; minibatches are uploaded to the GPU per step
    // (the full training set would be a single 188 MB buffer — over wgpu's
    // per-buffer limit).
    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    let num_inputs = data::NUM_FEATURES; // 784
    let num_outputs = data::NUM_CLASSES; // 10

    // ── §4.4.1 Initializing Model Parameters ─────────────────────────────────
    // Python (d2l):
    //   W = torch.normal(0, 0.01, size=(num_inputs, num_outputs), requires_grad=True)
    //   b = torch.zeros(num_outputs, requires_grad=True)
    let mut w = Tensor::<AdB, 2>::random(
        [num_inputs, num_outputs],
        Distribution::Normal(0.0, 0.01),
        &device,
    )
    .require_grad();
    let mut b = Tensor::<AdB, 2>::zeros([1, num_outputs], &device).require_grad();

    // Hyperparameters (same values as the book).
    let lr = 0.1;
    let num_epochs = 10;
    let batch_size = 256;

    println!(
        "=== §4.4 Softmax regression from scratch (Fashion-MNIST, {num_inputs}→{num_outputs}) ==="
    );
    for epoch in 0..num_epochs {
        let mut epoch_loss = 0.0f32;
        let mut n_samples = 0usize;
        let mut epoch_correct = 0.0f32;

        for host_batch in dataloader::data_iter(
            dataset.train.images.clone(),
            dataset.train.labels.clone(),
            batch_size,
        ) {
            // CPU → GPU upload of this minibatch (PyTorch's `.to(device)`).
            let x = dataloader::to_backend(host_batch.x, &device);
            let y = dataloader::to_backend_int(host_batch.y, &device);

            let y_hat = softmax_regression(x, w.clone(), b.clone());
            let l = cross_entropy(y_hat.clone(), y.clone()).mean();

            // Accumulate for the epoch report (book's Accumulator class).
            let bs = y.dims()[0];
            epoch_loss += l.clone().into_scalar() * bs as f32;
            epoch_correct += accuracy(y_hat, y) * bs as f32;
            n_samples += bs;

            let grads = l.backward();
            let w_grad = w.grad(&grads).expect("w requires grad");
            let b_grad = b.grad(&grads).expect("b requires grad");

            // Same manual SGD step as §3.4 (loss is already mean-reduced).
            w = Tensor::from_inner(w.inner() - w_grad.mul_scalar(lr)).require_grad();
            b = Tensor::from_inner(b.inner() - b_grad.mul_scalar(lr)).require_grad();
        }

        println!(
            "epoch {}, train loss {:.4}, train acc {:.3}",
            epoch + 1,
            epoch_loss / n_samples as f32,
            epoch_correct / n_samples as f32
        );
    }

    // Book's closing check: accuracy on the held-out test set. Evaluated in
    // host-side slices (same buffer-size reason as training).
    println!(
        "\ntest accuracy: {:.3}",
        test_accuracy(&dataset.test, &w, &b, &device)
    );
}

/// Computes test accuracy in host-resident chunks, uploading one slice at a time.
fn test_accuracy(
    test: &data::Split,
    w: &Tensor<AdB, 2>,
    b: &Tensor<AdB, 2>,
    device: &Device<AdB>,
) -> f32 {
    let n = test.images.dims()[0];
    let mut correct = 0.0f32;
    for start in (0..n).step_by(1000) {
        let len = 1000.min(n - start);
        let x = dataloader::to_backend(test.images.clone().narrow(0, start, len), device);
        let y = dataloader::to_backend_int(test.labels.clone().narrow(0, start, len), device);
        let y_hat = softmax_regression(x, w.clone(), b.clone());
        let bs = y_hat.dims()[0] as i32;
        let hits: f32 = y_hat
            .argmax(1)
            .equal(y.reshape([bs, 1]))
            .float()
            .sum()
            .into_scalar();
        correct += hits;
    }
    correct / n as f32
}

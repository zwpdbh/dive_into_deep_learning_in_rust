//! §7.2 Convolutions for Images (from scratch) — plus §7.3–7.5 demos
//! https://d2l.ai/chapter_convolutional-neural-networks/conv-layer.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! An MLP flattens the image and treats every pixel as an independent feature
//! — it has no idea two pixels are NEIGHBORS. A convolution fixes that with
//! two priors:
//!   * LOCALITY: a feature (edge, texture) is computed from a small window,
//!   * TRANSLATION INVARIANCE: the same window-weights (the KERNEL) are reused
//!     at every position — "weight sharing".
//!
//! The operation itself is cross-correlation: slide the kernel over the image,
//! multiply elementwise, sum. (Strictly, "convolution" flips the kernel first;
//! everyone in deep learning skips the flip — a learned kernel is the same
//! either way.)
//!
//!   Y[i, j] = Σ_a Σ_b  X[i+a, j+b] · K[a, b]
//!
//! Three demos: corr2d by hand, edge detection with a fixed kernel, and
//! LEARNING a kernel with SGD (a kernel is just a tiny bundle of weights).
//! Then §7.3–7.5 as concise demos: padding/stride, channels, pooling.
//!
//! Run with: cargo run -p d2l-cli -- ch72
//! (All tensors here are tiny — this section runs in seconds.)

use crate::{AdB, B};
use burn::nn::PaddingConfig2d;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{AvgPool2dConfig, MaxPool2dConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Distribution, Tensor};

// ── §7.2.2 The cross-correlation operation, from scratch ────────────────────
//
// Python (d2l):
//   def corr2d(X, K):
//       h, w = K.shape
//       Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
//       for i in range(Y.shape[0]):
//           for j in range(Y.shape[1]):
//               Y[i, j] = (X[i:i + h, j:j + w] * K).sum()
//       return Y
//
// Output shape: (H − kh + 1, W − kw + 1) — each output pixel is the dot
// product of the kernel with one image window. Narrow = Python's slicing.
fn corr2d<B: Backend>(x: Tensor<B, 2>, k: Tensor<B, 2>) -> Tensor<B, 2> {
    let [h, w] = x.dims();
    let [kh, kw] = k.dims();
    let out_h = h - kh + 1;
    let out_w = w - kw + 1;
    let mut cells = Vec::with_capacity(out_h * out_w);
    for i in 0..out_h {
        for j in 0..out_w {
            // (kh,kw) window at (i,j) × kernel, elementwise, then sum → scalar
            let window = x.clone().narrow(0, i, kh).narrow(1, j, kw);
            cells.push((window * k.clone()).sum());
        }
    }
    Tensor::cat(cells, 0).reshape([out_h, out_w])
}

/// The book's sanity check: X = [[0..9)], K = [[0,1],[2,3]] → [[19,25],[37,43]].
fn corr2d_sanity_check(device: &Device<AdB>) {
    let x =
        Tensor::<AdB, 2>::from_floats([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], device);
    let k = Tensor::<AdB, 2>::from_floats([[0.0, 1.0], [2.0, 3.0]], device);
    println!("corr2d(X, K) =\n{}", corr2d(x, k)); // expect [[19, 25], [37, 43]]
}

// ── §7.2.3 Edge detection with a FIXED kernel ───────────────────────────────
//
// Python (d2l): 6×8 image with a black vertical stripe; K = [[1, -1]] picks
// out horizontal CHANGES in intensity — i.e. vertical edges.
fn edge_detection(device: &Device<AdB>) {
    let x = Tensor::<AdB, 2>::ones([6, 8], device)
        .slice_assign([0..6, 2..6], Tensor::<AdB, 2>::zeros([6, 4], device));
    let k = Tensor::<AdB, 2>::from_floats([[1.0, -1.0]], device);
    println!("image (white-black-white stripe):\n{x}");
    println!(
        "corr2d with K = [1, -1] (±1 marks the two edges):\n{}",
        corr2d(x, k)
    );
}

// ── §7.2.4 LEARNING a kernel ────────────────────────────────────────────────
//
// Python (d2l): build Y = corr2d(X, [1,-1]), then learn K by gradient descent
// on the squared error — after training, K ≈ [[1.0, -1.0]].
//
// A kernel is just 2 learnable numbers: the SAME machinery as ch34's w and b
// (require_grad → backward → manual SGD step), nothing new. That's the point:
// convolution is not a special algorithm, just a different weight layout.
fn learn_kernel(device: &Device<AdB>) {
    let x = Tensor::<AdB, 2>::ones([6, 8], device)
        .slice_assign([0..6, 2..6], Tensor::<AdB, 2>::zeros([6, 4], device));
    let y = corr2d(
        x.clone(),
        Tensor::<AdB, 2>::from_floats([[1.0, -1.0]], device),
    );

    let mut k =
        Tensor::<AdB, 2>::random([1, 2], Distribution::Normal(0.0, 0.01), device).require_grad();
    // lr must be small: the loss SUMS over all 6×7=42 windows, so the
    // gradient is ~42 windows × 2 × error ≈ 80 per component at the start.
    let lr = 0.01;
    for epoch in 0..50 {
        let l = (corr2d(x.clone(), k.clone()) - y.clone())
            .powf_scalar(2.0)
            .sum();
        let grads = l.backward();
        let g = k.grad(&grads).expect("k requires grad");
        k = Tensor::from_inner(k.inner() - g.mul_scalar(lr)).require_grad();
        if (epoch + 1) % 10 == 0 {
            let loss: f32 = l.into_scalar();
            let kv: Vec<f32> = k.clone().into_data().to_vec().unwrap();
            println!(
                "epoch {}, loss {loss:.6}, kernel ≈ [{:.4}, {:.4}]",
                epoch + 1,
                kv[0],
                kv[1]
            );
        }
    }
}

// ── §7.3 Padding and Stride / §7.4 Channels / §7.5 Pooling (concise) ───────
//
// Python (d2l): nn.LazyConv2d(1, kernel_size=3, padding=1) etc.
// Output size along each dim: floor((n + 2p − k)/s) + 1.
fn shape_demos(device: &Device<B>) {
    let x = Tensor::<B, 4>::zeros([1, 1, 8, 8], device);
    let show =
        |name: &str, y: Tensor<B, 4>| println!("{name:>38}: {:?} -> {:?}", [1, 1, 8, 8], y.dims());

    // §7.3 padding: add a p-pixel border of zeros so edges get equal coverage.
    let conv = Conv2dConfig::new([1, 1], [3, 3]).init(device); // Valid: no padding
    show("k=3, Valid (no pad)", conv.forward(x.clone()));
    let conv = Conv2dConfig::new([1, 1], [3, 3])
        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)) // (top,left,bottom,right)
        .init(device);
    show("k=3, pad 1 (keeps 8x8)", conv.forward(x.clone()));
    let conv = Conv2dConfig::new([1, 1], [3, 3])
        .with_padding(PaddingConfig2d::Same) // computed to preserve size
        .init(device);
    show("k=3, Same", conv.forward(x.clone()));

    // §7.3 stride: jump s pixels per step — downsampling.
    let conv = Conv2dConfig::new([1, 1], [3, 3])
        .with_padding(PaddingConfig2d::Same)
        .with_stride([2, 2])
        .init(device);
    show("k=3, Same, stride 2", conv.forward(x.clone()));

    // §7.4 channels: weight shape [out_ch, in_ch, kh, kw] — each output channel
    // is a full (in_ch, kh, kw) detector; n input channels are SUMMED over.
    let conv: Conv2d<B> = Conv2dConfig::new([3, 8], [3, 3]).init(device);
    println!(
        "{:>38}: weight shape {:?}",
        "3 in-channels -> 8 out-channels",
        conv.weight.val().dims()
    );

    // §7.5 pooling: max keeps the strongest response in each window, avg
    // smooths. Standard pooling layers stride by the pool size (no overlap),
    // so a 4×4 input with pool 2×2 gives 2×2 — compare the scratch formula
    // floor((n − k)/s) + 1. (The book's scratch pool2d uses stride 1.)
    let x2 = Tensor::<B, 2>::from_floats(
        [
            [0.0, 1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0, 7.0],
            [8.0, 9.0, 10.0, 11.0],
            [12.0, 13.0, 14.0, 15.0],
        ],
        device,
    );
    let pool = MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init();
    let y = pool.forward(x2.clone().reshape([1, 1, 4, 4]));
    let vals: Vec<f32> = y.into_data().to_vec().unwrap();
    println!(
        "{:>38}: {:?} (expect [5.0, 7.0, 13.0, 15.0])",
        "max-pool 2x2 s2 of 4x4", vals
    );
    let avg = AvgPool2dConfig::new([2, 2]).with_strides([2, 2]).init();
    let vals: Vec<f32> = avg
        .forward(x2.reshape([1, 1, 4, 4]))
        .into_data()
        .to_vec()
        .unwrap();
    println!(
        "{:>38}: {:?} (expect [2.5, 4.5, 10.5, 12.5])",
        "  avg-pool values", vals
    );
}

pub fn run() {
    let device_ad = Device::<AdB>::default();

    println!("=== §7.2.2 corr2d from scratch (sliding window, multiply, sum) ===");
    corr2d_sanity_check(&device_ad);

    println!("\n=== §7.2.3 edge detection with a fixed kernel ===");
    edge_detection(&device_ad);

    println!("\n=== §7.2.4 learning the kernel K ≈ [1, -1] by SGD ===");
    learn_kernel(&device_ad);

    println!("\n=== §7.3–7.5 padding / stride / channels / pooling (burn configs) ===");
    shape_demos(&Device::<B>::default());
}

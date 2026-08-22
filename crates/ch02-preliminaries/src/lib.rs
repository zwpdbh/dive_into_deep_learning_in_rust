//! Chapter 2: Preliminaries — the d2l.ai examples rewritten in Rust with Burn.
//!
//! Corresponds to: https://d2l.ai/chapter_preliminaries/index.html
//!
//! Run with: cargo run -p d2l-cli -- ch02
//!
//! Backend: GPU (Wgpu/Vulkan, RTX 3090) by default — see `pub type B` below;
//! swap it to `burn::backend::NdArray<f32>` for a portable CPU run.

use burn::backend::{Autodiff, Wgpu};
use burn::tensor::{Device, Distribution, Int, Tensor};

/// Compute backend for this chapter: `Wgpu` = GPU via Vulkan (works on the
/// RTX 3090 without CUDA). For a portable CPU run, swap to `NdArray<f32>`.
type B = Wgpu;

/// Same backend wrapped for automatic differentiation (used in §2.5).
type AdB = Autodiff<B>;

pub fn run() {
    let device = Device::<B>::default();

    // ── §2.1.2 Creating tensors ─────────────────────────────────────────────
    println!("=== §2.1 Tensors ===");

    // x = torch.arange(12, dtype=torch.float32)
    let x = Tensor::<B, 1, Int>::arange(0..12, &device).float();
    println!("arange(12):\n{x}");

    // x.numel() / x.shape
    println!("numel: {}", x.clone().dims()[0]);

    // X = x.reshape(3, 4)
    let x = x.reshape([3, 4]);
    println!("reshaped to (3, 4):\n{x}");

    // torch.zeros((2, 3, 4))
    let zeros: Tensor<B, 3> = Tensor::zeros([2, 3, 4], &device);
    println!("zeros (2,3,4) shape: {:?}", zeros.dims());

    // torch.ones((2, 3, 4))
    let ones: Tensor<B, 3> = Tensor::ones([2, 3, 4], &device);
    println!("ones (2,3,4) shape: {:?}", ones.dims());

    // torch.randn(3, 4)
    let randn = Tensor::<B, 2>::random([3, 4], Distribution::Default, &device);
    println!("randn (3,4):\n{randn}");

    // torch.tensor([[2,1,4,3],[1,2,3,4],[4,3,2,1]])
    let from_list = Tensor::<B, 2>::from_floats(
        [
            [2.0, 1.0, 4.0, 3.0],
            [1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0],
        ],
        &device,
    );
    println!("from list:\n{from_list}");

    // ── §2.1.3 Indexing and slicing ─────────────────────────────────────────
    println!("\n=== Indexing & slicing ===");
    // X[-1], X[1:3]
    let last_row = x.clone().slice([2..3]);
    println!("last row:\n{last_row}");
    let rows_1_to_3 = x.clone().slice([1..3]);
    println!("rows 1..3:\n{rows_1_to_3}");

    // X[1, 2] = 17  — Burn tensors are immutable, so slice_assign returns a
    // NEW tensor instead of mutating in place.
    let x = x.slice_assign([1..2, 2..3], Tensor::<B, 2>::from_floats([[17.0]], &device));
    println!("after X[1, 2] = 17:\n{x}");

    // X[:2, :] = 12  — no broadcasting: the value must match the region's
    // shape exactly, so build a 2x4 tensor filled with 12.
    // [:2, :] accesses the first and second rows, where : takes all the elements along axis 1 (column).
    let x = x.slice_assign([0..2, 0..4], Tensor::<B, 2>::full([2, 4], 12.0, &device));
    println!("after X[:2, :] = 12:\n{x}");

    // ── §2.1.4–2.1.5 Operations ─────────────────────────────────────────────
    println!("\n=== Operations ===");
    // torch.exp(x)
    let a = Tensor::<B, 1>::from_floats([1.0, 2.0, 4.0, 8.0], &device);
    println!("exp:\n{}", a.clone().exp());

    // x + y, x - y, x * y, x / y, x ** y
    let y = Tensor::<B, 1>::from_floats([2.0, 2.0, 2.0, 2.0], &device);
    println!("x + y:\n{}", a.clone() + y.clone());
    println!("x * y:\n{}", a.clone() * y.clone());
    println!("x ** 2:\n{}", a.clone().powi_scalar(2));
    println!("x ** y:\n{}", a.clone().powf(y.clone()));

    // concatenate multiple tensors
    // torch.cat((X, Y), dim=0)
    let m = Tensor::<B, 2>::ones([2, 4], &device);
    let n = Tensor::<B, 2>::zeros([2, 4], &device);
    println!(
        "cat dim=0 shape: {:?}",
        Tensor::cat(vec![m.clone(), n.clone()], 0).dims()
    );
    println!(
        "cat dim=1 shape: {:?}",
        Tensor::cat(vec![m.clone(), n.clone()], 1).dims()
    );
    let bool_matrix = m.equal(n);
    println!(
        "construct a binary tensor via logical statements: {:?}",
        bool_matrix
    );

    // X.sum()
    let sum: f32 = x.clone().sum().into_scalar();
    println!("sum of X: {sum}");

    // Broadcasting: a (3,1) + b (1,2) -> (3,2)
    // torch: a = torch.arange(3).reshape((3, 1))
    let a = Tensor::<B, 1, Int>::arange(0..3, &device).reshape([3, 1]);
    // torch: b = torch.arange(2).reshape((1, 2))
    let b = Tensor::<B, 1, Int>::arange(0..2, &device).reshape([1, 2]);
    // torch: a + b  →  broadcast to (3, 2) — works in Burn too!
    let c: Tensor<B, 2, Int> = a + b;
    println!("{}", c);

    // ── §2.3 Linear algebra ─────────────────────────────────────────────────
    println!("\n=== §2.3 Linear algebra ===");

    // dot product: torch.dot(x, y)
    let v = Tensor::<B, 1>::from_floats([1.0, 2.0, 3.0], &device);
    let w = Tensor::<B, 1>::from_floats([4.0, 5.0, 6.0], &device);
    let dot: f32 = (v.clone() * w).sum().into_scalar();
    println!("dot([1,2,3], [4,5,6]) = {dot}");

    // matrix-vector and matrix-matrix products: torch.mv / torch.mm
    let mat = Tensor::<B, 2>::from_floats([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &device);
    println!("A @ v:\n{}", mat.clone().matmul(v.unsqueeze_dim(1)));

    let mat2 = Tensor::<B, 2>::from_floats([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]], &device);
    println!("A @ B:\n{}", mat.clone().matmul(mat2));

    // norms: torch.norm (Frobenius for matrices)
    let frobenius: f32 = mat.clone().powi_scalar(2).sum().sqrt().into_scalar();
    println!("‖A‖_F = {frobenius}");

    // ── §2.5 Automatic differentiation ──────────────────────────────────────
    println!("\n=== §2.5 Autodiff ===");
    // d2l example: y = 2 * x·x  =>  dy/dx = 4x
    let device_ad = Device::<AdB>::default();
    let x = Tensor::<AdB, 1>::from_floats([0.0, 1.0, 2.0, 3.0], &device_ad).require_grad();
    let y = (x.clone() * x.clone()).sum().mul_scalar(2.0);
    let grads = y.backward();
    let x_grad = x.grad(&grads).expect("gradient of x");
    println!("x = [0, 1, 2, 3], y = 2x·x");
    println!("dy/dx (expect [0, 4, 8, 12]):\n{x_grad}");

    // §2.5 Detaching computation: treat an intermediate result as a constant.
    // torch: y = x * x; u = y.detach(); z = u * x  →  dz/dx = u = x²
    let x = Tensor::<AdB, 1>::from_floats([0.0, 1.0, 2.0, 3.0], &device_ad).require_grad();
    let y = x.clone() * x.clone();
    let u = y.detach(); // cut from the graph: gradients won't flow through u
    let z = u * x.clone();
    let grads = z.sum().backward();
    let x_grad = x.grad(&grads).expect("gradient of x");
    println!("z = detach(x²) * x");
    println!("dz/dx (expect x² = [0, 1, 4, 9]):\n{x_grad}");

    // ── §2.6 Probability ────────────────────────────────────────────────────
    println!("\n=== §2.6 Probability ===");

    // fair_probs = torch.ones([6]) / 6
    let fair_probs = Tensor::<B, 1>::ones([6], &device).div_scalar(6.0);

    // torch.multinomial(fair_probs, n) — Burn has no multinomial sampler, so
    // roll our own with inverse-CDF sampling: draw u ~ Uniform(0, 1) and count
    // how many cumulative probabilities fall below it → face index 0..=5.
    let cumprobs = fair_probs.cumsum(0); // [1/6, 2/6, ..., 1]
    let roll_die = |n: usize| -> Tensor<B, 1, Int> {
        let u = Tensor::<B, 1>::random([n], Distribution::Uniform(0.0, 1.0), &device);
        // (n, 1) vs (1, 6) broadcast to (n, 6): one column per die face
        let hits: Tensor<B, 2, Int> = u
            .unsqueeze_dim(1)
            .greater(cumprobs.clone().unsqueeze_dim(0))
            .int()
            .sum_dim(1);
        hits.reshape([n])
    };

    // torch.multinomial(fair_probs, 1) and torch.multinomial(fair_probs, 10)
    println!("1 roll:  {}", roll_die(1));
    println!("10 rolls: {}", roll_die(10));

    // Law of large numbers: relative frequencies converge to the true probs.
    // d2l plots cumulative estimates over draws; we print checkpoints instead.
    let n = 10_000;
    let rolls = roll_die(n);
    let trials = Tensor::<B, 1, Int>::arange(1..n as i64 + 1, &device).float();
    println!("relative frequency per face after 1 / 10 / 100 / 1000 / 10000 rolls:");
    for face in 0..6i64 {
        let estimates = rolls.clone().equal_elem(face).float().cumsum(0) / trials.clone();
        let checkpoints: Vec<f32> = [0usize, 9, 99, 999, 9999]
            .iter()
            .map(|&i| estimates.clone().slice([i..i + 1]).into_scalar())
            .collect();
        println!(
            "  face {}: {checkpoints:.4?} (true: {:.4})",
            face + 1,
            1.0 / 6.0
        );
    }

    println!("\nDone. Chapter 2 complete!");
}

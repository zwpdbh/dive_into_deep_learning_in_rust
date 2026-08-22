//! §5.4 Numerical Stability and Initialization
//! https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! Deep networks multiply many matrices in sequence. Two failure modes:
//!   * EXPLODING values: products of many ~N(0,1) matrices grow exponentially
//!     (‖AB‖ can be ~‖A‖·‖B‖), overflowing f32 (max ~3.4e38).
//!   * VANISHING gradients: saturating activations (sigmoid, tanh) have
//!     near-zero slope for large |x|, so gradients through many such layers
//!     shrink to nothing — early layers stop learning.
//! Plus a design flaw rather than instability:
//!   * SYMMETRY: if all weights start equal, every hidden unit computes the
//!     same function forever — you paid for 256 units and got 1.
//! The standard fix is careful initialization, e.g. XAVIER:
//!     std = sqrt(2 / (fan_in + fan_out))
//! which keeps activations' variance roughly constant across layers.
//!
//! This file reproduces the book's three small demos (no training here).
//!
//! Run with: cargo run -p d2l-cli -- ch54

use burn::tensor::{Device, Distribution, Tensor};

use crate::{AdB, B};

pub fn run() {
    let device = Device::<B>::default();

    // ── Demo 1: exploding values ─────────────────────────────────────────────
    //
    // Python (d2l):
    //   M = torch.normal(0, 1, size=(4, 4))
    //   for i in range(100):
    //       M = M @ torch.normal(0, 1, size=(4, 4))
    //
    // Each multiplication can roughly double digit count; after 100 factors
    // the entries are ~1e25 — with 4×4 matrices. Real nets are bigger.
    println!("=== exploding values: product of 100 random 4×4 matrices ===");
    let mut m = Tensor::<B, 2>::random([4, 4], Distribution::Normal(0.0, 1.0), &device);
    println!("a single matrix:\n{m}");
    for _ in 0..100 {
        let next = Tensor::<B, 2>::random([4, 4], Distribution::Normal(0.0, 1.0), &device);
        m = m.matmul(next);
    }
    println!("after multiplying 100 matrices:\n{m}");

    // ── Demo 2: vanishing gradients through a saturating activation ─────────
    //
    // Python (d2l) plots sigmoid and its derivative. The terminal equivalent:
    // compute d(sigmoid)/dx at a few points WITH AUTODIFF (chapter 2 skill).
    // sigmoid'(x) = σ(x)(1−σ(x)) peaks at 0.25 near x=0 and decays like e⁻|x|.
    let ad_device = Device::<AdB>::default();
    let x = Tensor::<AdB, 1>::from_floats([-10.0, -5.0, 0.0, 5.0, 10.0], &ad_device).require_grad();
    let y = ((-x.clone()).exp() + 1.0).recip(); // sigmoid, from scratch (§5.1)
    let grads = y.sum().backward();
    let dx = x.grad(&grads).expect("x requires grad");
    println!("\n=== vanishing gradients: d(sigmoid)/dx at x = ±5, ±10 ===");
    println!("x:           [-10, -5, 0, 5, 10]");
    println!("sigmoid'(x): {dx}");
    println!("at |x|=10 the gradient is ~1e-4; through 10 such layers it's ~1e-40");

    // ── Demo 3: symmetry breaking & Xavier init ─────────────────────────────
    //
    // Python (d2l):  c = torch.ones((5, 5))  → every hidden unit identical.
    //
    // Constant init means unit i and unit j receive identical inputs, have
    // identical weights, and get identical gradients — they stay equal
    // forever. Random init breaks the symmetry. But HOW random matters:
    //   * too small (std → 0): activations vanish layer by layer
    //   * too large (std = 1): activations explode layer by layer
    // Xavier: std = sqrt(2/(fan_in + fan_out)) keeps variance ~constant.
    let fan_in = 784.0f32;
    let fan_out = 256.0f32;
    let xavier_std = (2.0 / (fan_in + fan_out)).sqrt();
    println!("\n=== initialization scale matters ===");
    println!("Xavier std for a 784→256 layer: {xavier_std:.4}");
    println!("(Burn has it built in: Initializer::XavierUniform / XavierNormal;)");
    println!("our ch45/ch52 used std=0.01 like the book — small but fine for");
    println!("2-layer nets; deep nets (chapter 8+) are where init really bites.");
}

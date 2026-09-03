// The Wgpu backend's types are enormous (wgpu-core validation structs), and
// `optim.step` over a Module hits rustc's default trait-solver recursion limit.
#![recursion_limit = "256"]

//! Chapter 8: Modern Convolutional Neural Networks — d2l.ai in Rust with Burn.
//!
//! Corresponds to: https://d2l.ai/chapter_convolutional-modern/index.html
//!
//! Sections ported (the chapter's "fast path" — see the book notes page):
//!   §8.2 `ch82` — VGG: the network-in-BLOCKS pattern; a `VggBlock` is
//!                 num_convs × (conv 3×3 pad same + ReLU) then max-pool 2
//!   §8.3 `ch83` — NiN: 1×1 convs as a per-pixel channel MLP, and GLOBAL
//!                 AVERAGE POOLING — the head that makes a net accept any
//!                 input size (demonstrated live on 28×28 and 64×64 inputs)
//!   §8.4 `ch84` — GoogLeNet: the INCEPTION BLOCK only (parallel branches +
//!                 channel concat + 1×1 bottlenecks) — the construct that
//!                 recurs in SSD heads / U-Net / FPNs; full network skipped
//!   §8.5 `ch85` — BatchNorm: the book's from-scratch batch_norm(), then the
//!                 concise nn.BatchNorm LeNet; includes Burn's train/eval
//!                 dispatch gotcha and the `model.valid()` idiom
//!   §8.6 `ch86` — ResNet: residual blocks y = F(x) + x with the 1×1
//!                 shortcut for shape changes; a mini ResNet with a GAP head
//! Sections skipped: §8.1 AlexNet (historical: ReLU+dropout+bigger LeNet),
//! §8.7 DenseNet (concat shortcuts — a one-line diff from ResNet's add),
//! and the full GoogLeNet (only its block is ported, see ch84) — the ideas
//! are covered in the book notes.
//!
//! INPUT-SIZE NOTE: the book trains every net on Fashion-MNIST resized to
//! 224×224 (ResNet: 96×96). We keep the native 28×28 — the GAP-headed nets
//! (NiN, ResNet) don't care about input size at all, and VGG is trimmed to
//! 3 blocks. Architectures are otherwise the book's.
//!
//! Run sections via the CLI app, e.g.: cargo run -p d2l-cli -- ch83
//!
//! Backend: GPU (Wgpu/Vulkan, RTX 3090) by default — see `pub type B` below;
//! swap it to `burn::backend::NdArray<f32>` for a portable CPU run.

pub mod ch82;
pub mod ch83;
pub mod ch84;
pub mod ch85;
pub mod ch86;

use burn::backend::{Autodiff, Wgpu};

/// Compute backend for this chapter: `Wgpu` = GPU via Vulkan (works on the
/// RTX 3090 without CUDA). For a portable, deterministic CPU run, swap to:
///   pub type B = burn::backend::NdArray<f32>;
pub type B = Wgpu;

/// The same backend with autodiff enabled — used by the training sections.
pub type AdB = Autodiff<B>;

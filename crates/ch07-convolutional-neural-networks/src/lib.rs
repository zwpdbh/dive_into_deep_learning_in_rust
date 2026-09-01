// The Wgpu backend's types are enormous (wgpu-core validation structs), and
// `optim.step` over a Module hits rustc's default trait-solver recursion limit.
#![recursion_limit = "256"]

//! Chapter 7: Convolutional Neural Networks — d2l.ai in Rust with Burn.
//!
//! Corresponds to: https://d2l.ai/chapter_convolutional-neural-networks/index.html
//!
//! Sections ported:
//!   §7.2 `ch72` — cross-correlation from scratch (corr2d), edge detection,
//!                 learning a kernel by SGD; plus §7.3–7.5 demos: padding,
//!                 stride, channels, pooling (scratch max-pool vs nn configs)
//!   §7.6 `ch76` — LeNet on Fashion-MNIST (Conv→pool→Conv→pool→MLP head),
//!                 trained with the shared d2l_common Trainer — no changes
//!                 needed: a CNN satisfies the ImageClassifier contract as-is
//! Sections skipped: §7.1 (theory — why conv; see the book notes page).
//!
//! Run sections via the CLI app, e.g.: cargo run -p d2l-cli -- ch72
//!
//! Backend: GPU (Wgpu/Vulkan, RTX 3090) by default — see `pub type B` below;
//! swap it to `burn::backend::NdArray<f32>` for a portable CPU run.

pub mod ch72;
pub mod ch76;

use burn::backend::{Autodiff, Wgpu};

/// Compute backend for this chapter: `Wgpu` = GPU via Vulkan (works on the
/// RTX 3090 without CUDA). For a portable, deterministic CPU run, swap to:
///   pub type B = burn::backend::NdArray<f32>;
pub type B = Wgpu;

/// The same backend with autodiff enabled — used by the training sections.
pub type AdB = Autodiff<B>;

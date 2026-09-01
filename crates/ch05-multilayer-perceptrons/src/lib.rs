// The Wgpu backend's types are enormous (wgpu-core validation structs), and
// `optim.step` over a Module hits rustc's default trait-solver recursion limit.
#![recursion_limit = "256"]

//! Chapter 5: Multilayer Perceptrons — d2l.ai in Rust with Burn.
//!
//! Corresponds to: https://d2l.ai/chapter_multilayer-perceptrons/index.html
//!
//! Sections ported:
//!   §5.2 `ch52` — MLP implementation: from scratch (manual ReLU, two affine
//!                 layers) and concise (nn::Linear + relu + CrossEntropyLoss)
//!   §5.4 `ch54` — numerical stability: exploding-gradient demo, Xavier init
//!   §5.6 `ch56` — dropout: dropout_layer from scratch and nn::Dropout concise
//!   §5.7 `ch57` — Kaggle house prices: CSV loading, hand-rolled pandas-style
//!                 preprocessing (standardize / one-hot / NaN), k-fold CV,
//!                 submission file
//! Sections skipped (theory only): §5.1 (activation-function helpers live in
//! ch52), §5.3, §5.5.
//!
//! Run sections via the CLI app, e.g.: cargo run -p d2l-cli -- ch52
//!
//! Backend: GPU (Wgpu/Vulkan, RTX 3090) by default — see `pub type B` below;
//! swap it to `burn::backend::NdArray<f32>` for a portable CPU run.

pub mod ch52;
pub mod ch54;
pub mod ch56;
pub mod ch57;

use burn::backend::{Autodiff, Wgpu};

/// Compute backend for this chapter: `Wgpu` = GPU via Vulkan (works on the
/// RTX 3090 without CUDA). For a portable, deterministic CPU run, swap to:
///   pub type B = burn::backend::NdArray<f32>;
pub type B = Wgpu;

/// The same backend with autodiff enabled — used by the training sections.
pub type AdB = Autodiff<B>;

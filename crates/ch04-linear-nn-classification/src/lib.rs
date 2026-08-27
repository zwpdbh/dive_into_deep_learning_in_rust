// The Wgpu backend's types are enormous (wgpu-core validation structs), and
// `optim.step` over a Module hits rustc's default trait-solver recursion limit.
#![recursion_limit = "256"]

//! Chapter 4: Linear Neural Networks for Classification — d2l.ai in Rust with Burn.
//!
//! Corresponds to: https://d2l.ai/chapter_linear-classification/index.html
//!
//! Sections ported:
//!   §4.2 `ch42` — Fashion-MNIST dataset: IDX parsing, inspection, minibatches
//!   §4.4 `ch44` — softmax regression from scratch (raw `Param` tensors,
//!                 hand-written softmax + cross-entropy, trained by the
//!                 shared `d2l_common::trainer::Trainer`)
//!   §4.5 `ch45` — concise softmax regression (nn::Linear + CrossEntropyLoss)
//! Sections skipped (PyTorch scaffolding / theory only): §4.1, §4.3, §4.6.
//!
//! Run sections via the CLI app, e.g.: cargo run -p d2l-cli -- ch44
//!
//! Backend: GPU (Wgpu/Vulkan, RTX 3090) by default — see `pub type B` below;
//! swap it to `burn::backend::NdArray<f32>` for a portable CPU run.

pub mod ch42;
pub mod ch44;
pub mod ch45;

/// §4.2 Fashion-MNIST loading — shared implementation lives in `d2l-common`
/// (chapter 5 needs it too); re-exported so `crate::data::...` still works.
pub use d2l_common::fashion_mnist as data;

/// §3.3.2 minibatch iteration — shared implementation lives in `d2l-common`;
/// re-exported so `crate::dataloader` still works.
pub use d2l_common::dataloader;

use burn::backend::{Autodiff, Wgpu};

/// Compute backend for this chapter: `Wgpu` = GPU via Vulkan (works on the
/// RTX 3090 without CUDA). For a portable, deterministic CPU run, swap to:
///   pub type B = burn::backend::NdArray<f32>;
pub type B = Wgpu;

/// The same backend with autodiff enabled — used by the training sections.
pub type AdB = Autodiff<B>;

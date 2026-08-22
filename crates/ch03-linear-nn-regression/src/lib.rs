// The Wgpu backend's types are enormous (wgpu-core validation structs), and
// `optim.step` over a Module hits rustc's default trait-solver recursion limit.
#![recursion_limit = "256"]

//! Chapter 3: Linear Neural Networks for Regression — d2l.ai in Rust with Burn.
//!
//! Corresponds to: https://d2l.ai/chapter_linear-regression/index.html
//!
//! Run sections via the CLI app, e.g.: cargo run -p d2l-cli -- ch33
//!
//! Backend: GPU (Wgpu/Vulkan, RTX 3090) by default — see `pub type B` below;
//! swap it to `burn::backend::NdArray<f32>` for a portable CPU run.

pub mod ch33;
pub mod ch34;
pub mod ch35;
pub mod ch37;
pub mod data;

/// §3.3.2 minibatch iteration — shared implementation lives in `d2l-common`
/// (chapter 4 needs it too); re-exported so `crate::dataloader` still works.
pub use d2l_common::dataloader;

use burn::backend::{Autodiff, Wgpu};

/// Compute backend for this chapter: `Wgpu` = GPU via Vulkan (works on the
/// RTX 3090 without CUDA). For a portable, deterministic CPU run, swap to:
///   pub type B = burn::backend::NdArray<f32>;
pub type B = Wgpu;

/// The same backend with autodiff enabled — used by the training sections.
pub type AdB = Autodiff<B>;

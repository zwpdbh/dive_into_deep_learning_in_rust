//! Chapter 3: Linear Neural Networks for Regression — d2l.ai in Rust with Burn.
//!
//! Corresponds to: https://d2l.ai/chapter_linear-regression/index.html
//!
//! Run sections via the CLI app, e.g.: cargo run -p d2l-cli -- ch33
//!
//! To run on your GPU instead, swap the backend:
//!   type B = burn::backend::Wgpu;   // uses Vulkan, works on NVIDIA without CUDA

pub mod ch33;
pub mod ch34;
pub mod ch35;
pub mod data;
pub mod dataloader;

use burn::backend::NdArray;

/// Compute backend for this chapter (NdArray = CPU, portable and deterministic).
pub type B = NdArray<f32>;

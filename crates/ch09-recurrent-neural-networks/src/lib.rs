// The Wgpu backend's types are enormous (wgpu-core validation structs), and
// `optim.step` over a Module hits rustc's default trait-solver recursion limit.
#![recursion_limit = "256"]

//! Chapter 9: Recurrent Neural Networks — d2l.ai in Rust with Burn.
//!
//! Corresponds to: https://d2l.ai/chapter_recurrent-neural-networks/index.html
//!
//! Sections ported:
//!   §9.2 `ch92` — text → sequence data: normalization, char tokenization,
//!                 Vocab, the Time Machine corpus as a flat id stream;
//!                 one_hot encoding demo (no training)
//!   §9.5 `ch95` — RNN FROM SCRATCH: raw Param tensors, one-hot inputs,
//!                 explicit time loop h = tanh(xW_xh + hW_hh + b), trained by
//!                 the shared d2l_common::lm trainer (truncated BPTT,
//!                 gradient clipping, perplexity, greedy sampling)
//!   §9.6 `ch96` — CONCISE RNN: burn::nn::Rnn + Linear head — same CharLm
//!                 contract, one-tenth the code
//! Sections skipped: §9.1 (autoregressive sine demo — just an MLP; see the
//! book notes), §9.3/9.4/9.7 (theory — language models, RNN math, BPTT;
//! see the book notes).
//!
//! Run sections via the CLI app, e.g.: cargo run -p d2l-cli -- ch95
//!
//! Backend: GPU (Wgpu/Vulkan, RTX 3090) by default — see `pub type B` below;
//! swap it to `burn::backend::NdArray<f32>` for a portable CPU run.

pub mod ch92;
pub mod ch95;
pub mod ch96;

use burn::backend::{Autodiff, Wgpu};

/// Compute backend for this chapter: `Wgpu` = GPU via Vulkan (works on the
/// RTX 3090 without CUDA). For a portable, deterministic CPU run, swap to:
///   pub type B = burn::backend::NdArray<f32>;
pub type B = Wgpu;

/// The same backend with autodiff enabled — used by the training sections.
pub type AdB = Autodiff<B>;

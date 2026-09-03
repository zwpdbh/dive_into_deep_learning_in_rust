// The Wgpu backend's types are enormous (wgpu-core validation structs), and
// `optim.step` over a Module hits rustc's default trait-solver recursion limit.
#![recursion_limit = "256"]

//! Chapter 10: Modern Recurrent Neural Networks — d2l.ai in Rust with Burn.
//!
//! Corresponds to: https://d2l.ai/chapter_recurrent-modern/index.html
//!
//! Sections ported:
//!   §10.1 `ch101` — LSTM: from scratch (raw Param tensors, four gates,
//!                   explicit cell state c = f⊙c + i⊙g) and concise
//!                   (burn::nn::Lstm + Linear head) — both CharLm models
//!                   trained on Time Machine by the shared LmTrainer
//!   §10.2 `ch102` — GRU: from scratch (reset/update gates) and concise
//!                   (burn::nn::Gru) — same CharLm contract
//!   §10.3 `ch103` — DEEP RNN: StackedLstm, two burn::nn::Lstm modules
//!                   chained; state is a tuple of per-layer LstmStates
//!   §10.4 `ch104` — BIDIRECTIONAL RNN: burn::nn::BiLstm trained as a char
//!                   LM — deliberately, to demonstrate WHY the book warns
//!                   against it (it peeks at the future)
//!   §10.5 `ch105` — MACHINE TRANSLATION DATASET: the fra-eng pipeline
//!                   (preprocess, word-level tokenization, Vocabs with
//!                   <pad>/<bos>/<eos>, truncate/pad, arrays) — data only,
//!                   no training; loader reused by ch107
//!   §10.7 `ch107` — SEQ2SEQ: GRU encoder–decoder with teacher forcing,
//!                   masked cross-entropy, Adam + gradient clipping, greedy
//!                   decoding and BLEU — the chapter's mini-project
//!   §10.8 `ch108` — BEAM SEARCH: the classic toy example as a pure
//!                   function (no tensors needed)
//! Sections skipped: §10.6 (encoder–decoder is the abstract pattern —
//! noted and instantiated in ch107).
//!
//! Run sections via the CLI app, e.g.: cargo run -p d2l-cli -- ch101
//!
//! Backend: GPU (Wgpu/Vulkan, RTX 3090) by default — see `pub type B` below;
//! swap it to `burn::backend::NdArray<f32>` for a portable CPU run.

pub mod ch101;
pub mod ch102;
pub mod ch103;
pub mod ch104;
pub mod ch105;
pub mod ch107;
pub mod ch108;

use burn::backend::{Autodiff, Wgpu};

/// Compute backend for this chapter: `Wgpu` = GPU via Vulkan (works on the
/// RTX 3090 without CUDA). For a portable, deterministic CPU run, swap to:
///   pub type B = burn::backend::NdArray<f32>;
pub type B = Wgpu;

/// The same backend with autodiff enabled — used by the training sections.
pub type AdB = Autodiff<B>;

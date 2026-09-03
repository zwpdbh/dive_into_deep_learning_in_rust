//! d2l-common — utilities shared by 2+ chapter crates.
//!
//! Per AGENTS.md, chapter crates stay minimal and self-contained; code only
//! moves here once multiple chapters need it. Currently:
//!   * `dataloader` — the §3.3.2 shuffled-minibatch iterator, generic over
//!     tensor type (used by chapters 3 and 4).
//!   * `fashion_mnist` — the §4.2 Fashion-MNIST IDX loader (used by
//!     chapters 4 and 5).
//!   * `trainer` — the d2l `Trainer` / `trainer.fit(model, data)` pattern:
//!     one generic SGD classification loop (`ImageClassifier` trait +
//!     `Trainer` struct) shared by the chapter models.
//!   * `text` — the §9.2 text pipeline: `Vocab`, char tokenization, and the
//!     Time Machine corpus loader (used by chapters 9 and 10).
//!   * `lm` — the §9.5 char-LM machinery: the `CharLm` trait (opaque recurrent
//!     state), sequential partitioning, truncated-BPTT `train_lm` loop with
//!     gradient clipping, perplexity logging, and greedy `predict` (used by
//!     chapters 9 and 10).

pub mod dataloader;
pub mod fashion_mnist;
pub mod lm;
pub mod text;
pub mod trainer;

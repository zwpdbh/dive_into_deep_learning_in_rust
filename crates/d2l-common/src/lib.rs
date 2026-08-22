//! d2l-common — utilities shared by 2+ chapter crates.
//!
//! Per AGENTS.md, chapter crates stay minimal and self-contained; code only
//! moves here once multiple chapters need it. Currently:
//!   * `dataloader` — the §3.3.2 shuffled-minibatch iterator, generic over
//!     tensor type (used by chapters 3 and 4).
//!   * `fashion_mnist` — the §4.2 Fashion-MNIST IDX loader (used by
//!     chapters 4 and 5).

pub mod dataloader;
pub mod fashion_mnist;

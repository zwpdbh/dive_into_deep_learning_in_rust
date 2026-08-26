//! §3.3.2 Reading the Dataset — minibatch iteration, implemented from scratch.
//!
//! Python (d2l):
//!   def data_iter(batch_size, features, labels):
//!       num_examples = len(features)
//!       indices = list(range(num_examples))
//!       random.shuffle(indices)
//!       for i in range(0, num_examples, batch_size):
//!           batch_indices = indices[i: min(i + batch_size, num_examples)]
//!           yield features[batch_indices], labels[batch_indices]
//!
//! The algorithm is universal and worth remembering: **shuffle the indices,
//! then slice into batches**. Every framework's DataLoader does exactly this
//! under the hood (plus parallel loading, which we don't need yet).
//!
//! Note: Burn ships a built-in `burn::data::dataloader::DataLoader` with a
//! `Batcher` trait — that's the "concise" way. This module stays deliberately
//! from-scratch for learning purposes.
//!
//! Generic over the feature/label tensor types via [`SelectRows`], so one
//! implementation serves regression (x: `Tensor<B,2>`, y: `Tensor<B,2>`) and
//! classification (y: `Tensor<B,1,Int>`) chapters alike.

use burn::backend::NdArray;
use burn::tensor::backend::Backend;
use burn::tensor::{BasicOps, Device, Int, Tensor};
use rand::seq::SliceRandom;

/// The host (CPU) backend datasets live on (see `fashion_mnist`).
type HostB = NdArray<f32>;

// ── Host → compute-backend transfer ─────────────────────────────────────────
//
// The dataset stays on the CPU (60,000 images × 784 f32 = 188 MB whatever
// the shape, which exceeds wgpu's per-buffer limit — and holding data on the
// host is what real pipelines do anyway). Each minibatch is uploaded per step:
//
//   Python (d2l, implicit): the DataLoader yields CPU tensors and the
//   trainer moves them: `batch = [t.to(device) for t in batch]`.

/// Uploads a host float tensor to a compute backend (CPU → GPU).
pub fn to_backend<B: Backend, const D: usize>(
    t: Tensor<HostB, D>,
    device: &Device<B>,
) -> Tensor<B, D> {
    Tensor::from_data(t.into_data(), device)
}

/// Uploads a host Int (label) tensor to a compute backend.
/// (`from_data` handles the i64→i32 element conversion between backends.)
pub fn to_backend_int<B: Backend>(
    t: Tensor<HostB, 1, Int>,
    device: &Device<B>,
) -> Tensor<B, 1, Int> {
    Tensor::from_data(t.into_data(), device)
}

/// A tensor (of any rank/mode) whose ROWS (dim 0) can be counted and gathered
/// by index — the two operations minibatch iteration needs.
pub trait SelectRows: Clone {
    /// Number of rows (samples) along dim 0.
    fn num_rows(&self) -> usize;
    /// Gathers the rows at `indices` — the Rust equivalent of Python's
    /// fancy indexing `tensor[batch_indices]`.
    fn select_rows(&self, indices: &[usize]) -> Self;
}

/// Builds the index tensor on the tensor's device and gathers rows along dim 0.
/// Generic over the tensor KIND (Float/Int/Bool) so labels work too.
fn gather_rows<B: Backend, const D: usize, K: BasicOps<B>>(
    t: &Tensor<B, D, K>,
    indices: &[usize],
) -> Tensor<B, D, K> {
    let idx = Tensor::<B, 1, Int>::from_ints(
        indices
            .iter()
            .map(|&i| i as i32)
            .collect::<Vec<_>>()
            .as_slice(),
        &t.device(),
    );
    t.clone().select(0, idx)
}

impl<B: Backend> SelectRows for Tensor<B, 1> {
    fn num_rows(&self) -> usize {
        self.dims()[0]
    }
    fn select_rows(&self, indices: &[usize]) -> Self {
        gather_rows(self, indices)
    }
}

impl<B: Backend> SelectRows for Tensor<B, 2> {
    fn num_rows(&self) -> usize {
        self.dims()[0]
    }
    fn select_rows(&self, indices: &[usize]) -> Self {
        gather_rows(self, indices)
    }
}

impl<B: Backend> SelectRows for Tensor<B, 3> {
    fn num_rows(&self) -> usize {
        self.dims()[0]
    }
    fn select_rows(&self, indices: &[usize]) -> Self {
        gather_rows(self, indices)
    }
}

/// Rank-4: image batches in (N, C, H, W) — Fashion-MNIST keeps its spatial
/// shape now (the model decides whether to flatten), so minibatching needs it.
impl<B: Backend> SelectRows for Tensor<B, 4> {
    fn num_rows(&self) -> usize {
        self.dims()[0]
    }
    fn select_rows(&self, indices: &[usize]) -> Self {
        gather_rows(self, indices)
    }
}

impl<B: Backend> SelectRows for Tensor<B, 1, Int> {
    fn num_rows(&self) -> usize {
        self.dims()[0]
    }
    fn select_rows(&self, indices: &[usize]) -> Self {
        gather_rows(self, indices)
    }
}

/// One minibatch: (features, labels).
pub struct Batch<X, Y> {
    pub x: X,
    pub y: Y,
}

/// Iterator that yields shuffled minibatches over a fixed dataset.
/// The last batch may be smaller than `batch_size` (same as the book).
pub struct BatchIter<X: SelectRows, Y: SelectRows> {
    x: X,
    y: Y,
    indices: Vec<usize>,
    batch_size: usize,
    cursor: usize,
}

/// Builds a shuffled-minibatch iterator over `(x, y)`.
pub fn data_iter<X: SelectRows, Y: SelectRows>(x: X, y: Y, batch_size: usize) -> BatchIter<X, Y> {
    let n = x.num_rows();
    let mut indices: Vec<usize> = (0..n).collect();
    indices.shuffle(&mut rand::rng());
    BatchIter {
        x,
        y,
        indices,
        batch_size,
        cursor: 0,
    }
}

impl<X: SelectRows, Y: SelectRows> Iterator for BatchIter<X, Y> {
    type Item = Batch<X, Y>;

    fn next(&mut self) -> Option<Batch<X, Y>> {
        if self.cursor >= self.indices.len() {
            return None;
        }
        let end = (self.cursor + self.batch_size).min(self.indices.len());
        let batch_indices = &self.indices[self.cursor..end];
        self.cursor = end;

        Some(Batch {
            x: self.x.select_rows(batch_indices),
            y: self.y.select_rows(batch_indices),
        })
    }
}

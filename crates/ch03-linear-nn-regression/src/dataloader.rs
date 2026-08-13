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
//! `Batcher` trait — that's the "concise" way, which we'll use later.
//! This module is the from-scratch version for learning purposes.

use burn::tensor::{Int, Tensor, backend::Backend};
use rand::seq::SliceRandom;

/// One minibatch: (features, labels).
pub struct Batch<B: Backend> {
    pub x: Tensor<B, 2>,
    pub y: Tensor<B, 2>,
}

/// Iterator that yields shuffled minibatches over a fixed dataset.
/// The last batch may be smaller than `batch_size` (same as the book).
pub struct BatchIter<B: Backend> {
    x: Tensor<B, 2>,
    y: Tensor<B, 2>,
    indices: Vec<usize>,
    batch_size: usize,
    cursor: usize,
}

/// Builds a shuffled-minibatch iterator over `(x, y)`.
pub fn data_iter<B: Backend>(x: Tensor<B, 2>, y: Tensor<B, 2>, batch_size: usize) -> BatchIter<B> {
    let n = x.dims()[0];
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

impl<B: Backend> Iterator for BatchIter<B> {
    type Item = Batch<B>;

    fn next(&mut self) -> Option<Batch<B>> {
        if self.cursor >= self.indices.len() {
            return None;
        }
        let end = (self.cursor + self.batch_size).min(self.indices.len());
        let batch_indices = &self.indices[self.cursor..end];
        self.cursor = end;

        // Gather the rows at `batch_indices` — the Rust equivalent of
        // Python's fancy indexing `features[batch_indices]`.
        let idx = Tensor::<B, 1, Int>::from_ints(
            batch_indices
                .iter()
                .map(|&i| i as i32)
                .collect::<Vec<_>>()
                .as_slice(),
            &self.x.device(),
        );
        Some(Batch {
            x: self.x.clone().select(0, idx.clone()),
            y: self.y.clone().select(0, idx),
        })
    }
}

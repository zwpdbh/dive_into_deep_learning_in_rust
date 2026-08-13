//! §3.3 Synthetic Regression Data
//! https://d2l.ai/chapter_linear-regression/synthetic-regression-data.html

use crate::{B, data, dataloader};
use burn::tensor::backend::Backend;

pub fn run() {
    let device = <B as Backend>::Device::default();

    // ── §3.3.1 Generating the Dataset ────────────────────────────────────────
    // y = X·w + b + ε, with true w = [2, -3.4], b = 4.2 (same values as the book).
    println!("=== §3.3.1 Synthetic data ===");

    let true_w = [2.0, -3.4];
    let true_b = 4.2;
    let dataset = data::generate::<B>(&true_w, true_b, 1000, 0.01, &device);

    println!("x shape: {:?}", dataset.x.dims()); // (1000, 2)
    println!("y shape: {:?}", dataset.y.dims()); // (1000, 1)

    // The book plots x[:, 1] vs y as a scatter plot. We skip plotting and
    // instead sanity-check numerically: mean(y) should be ≈ b, since the
    // mean of X·w and of the noise are both ≈ 0.
    let mean_y: f32 = dataset.y.clone().mean().into_scalar();
    println!("mean(y) = {mean_y:.3}  (true b = {true_b})");

    // ── §3.3.2 Reading the Dataset ───────────────────────────────────────────
    // Shuffled minibatch iteration: the core of every DataLoader.
    println!("\n=== §3.3.2 Minibatch iteration ===");

    let batch_size = 10;
    let mut n_batches = 0;
    for batch in dataloader::data_iter(dataset.x.clone(), dataset.y.clone(), batch_size) {
        if n_batches == 0 {
            // Print the first batch like the book does.
            println!("first batch x:\n{}", batch.x);
            println!("first batch y:\n{}", batch.y);
        }
        n_batches += 1;
    }
    println!("{n_batches} batches of size {batch_size} over 1000 samples");
}

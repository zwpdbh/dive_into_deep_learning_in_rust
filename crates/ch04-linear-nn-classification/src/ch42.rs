//! §4.2 The Image Classification Dataset
//! https://d2l.ai/chapter_linear-classification/image-classification-dataset.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! Switching from regression (chapter 3) to CLASSIFICATION means new data:
//! Fashion-MNIST — 60,000 train + 10,000 test grayscale 28×28 images of
//! clothing in 10 classes. It looks like MNIST (handwritten digits) but is
//! slightly harder, and small enough to train on CPU in seconds.
//!
//! This section is about the DATA plumbing every vision task needs:
//!   1. load the raw files into tensors  (see `data.rs` — we parse the IDX
//!      binary format ourselves instead of using torchvision)
//!   2. inspect a few examples           (the book uses matplotlib; we are a
//!      CLI, so we render ASCII art — close enough to sanity-check labels)
//!   3. iterate in minibatches, and time it (data loading must not become
//!      the bottleneck; the book measures with a Timer, we use Instant)
//!
//! Run with: cargo run -p d2l-cli -- ch42

use crate::{data, dataloader};
use std::time::Instant;

pub fn run() {
    println!("=== §4.2 Loading Fashion-MNIST (parsing IDX files ourselves) ===");
    let t0 = Instant::now();
    // The dataset loads onto the HOST (CPU) — minibatches are uploaded to the
    // GPU per training step (see ch44). A single 60k×784 f32 tensor is 188 MB,
    // over wgpu's per-buffer limit, and host-side data is the real-world
    // pattern anyway.
    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );
    println!(
        "loaded {:?} images in {:?}",
        dataset.train.images.dims()[0] + dataset.test.images.dims()[0],
        t0.elapsed()
    );

    // Book: len(mnist_train), len(mnist_test), and the shape of one image.
    println!(
        "train: {:?} images, test: {:?} images; one image = 28×28 = {} features",
        dataset.train.images.dims()[0],
        dataset.test.images.dims()[0],
        dataset.train.images.dims()[1]
    );

    // Book: show_images(X[0:18], ...) — visualize a few training examples.
    // We can't pop up matplotlib windows in a terminal, so render the first
    // few images as ASCII art with their class labels.
    println!("\nfirst 4 training examples (ASCII-art version of the book's figure):");
    for i in 0..4 {
        // Labels are always host tensors (NdArray → i64 elements).
        let label: i64 = dataset.train.labels.clone().narrow(0, i, 1).into_scalar();
        let row: Vec<f32> = dataset
            .train
            .images
            .clone()
            .narrow(0, i, 1)
            .into_data()
            .to_vec()
            .expect("f32 image data");
        println!("label {label} = {}", data::LABEL_NAMES[label as usize]);
        print!("{}", ascii_art(&row));
    }

    // Book: timer test — reading the whole training set in minibatches.
    // `data_iter` is our §3.3-style from-scratch iterator (shuffled indices
    // + row gather); frameworks add parallel workers on top of this idea.
    let batch_size = 256;
    let t0 = Instant::now();
    let mut n_batches = 0;
    for batch in dataloader::data_iter(
        dataset.train.images.clone(),
        dataset.train.labels.clone(),
        batch_size,
    ) {
        // Force the batch shapes like the book's `for X, y in train_iter`.
        let _ = (batch.x.dims(), batch.y.dims());
        n_batches += 1;
    }
    println!(
        "\nreading the full training set: {n_batches} batches of ≤{batch_size} in {:?}",
        t0.elapsed()
    );
}

/// Renders one 28×28 image (784 floats in [0,1]) as ASCII art.
/// Dark pixels (low value) = sparse chars, bright pixels = dense chars.
fn ascii_art(pixels: &[f32]) -> String {
    const RAMP: &[u8] = b" .:-=+*#%@";
    let mut out = String::new();
    for y in 0..28 {
        for x in 0..28 {
            let v = pixels[y * 28 + x].clamp(0.0, 1.0);
            out.push(RAMP[(v * (RAMP.len() - 1) as f32) as usize] as char);
        }
        out.push('\n');
    }
    out
}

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
//!      CLI, so we render with ANSI-truecolor half blocks — the terminal
//!      `imshow` — and also save a PNG strip to target/tmp/ for viewing)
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
        "train: {:?} images, test: {:?} images; one image = 28x28 = {} features",
        dataset.train.images.dims()[0],
        dataset.test.images.dims()[0],
        dataset.train.images.dims()[1]
    );

    // Book: show_images(X[0:18], ...) — visualize a few training examples.
    // We can't pop up matplotlib windows in a terminal, so render the first
    // few images with truecolor half blocks (or ASCII art as a fallback),
    // with their class labels. The same strip is also saved as a PNG under
    // target/tmp/ for closer inspection in an image viewer.
    println!("\nfirst 4 training examples (terminal version of the book's figure):");
    let mut rows = Vec::new();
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
        print!("{}", render_image(&row));
        rows.push(row);
    }
    let png_path = std::path::Path::new("target/tmp/ch42-examples.png");
    if let Some(dir) = png_path.parent() {
        std::fs::create_dir_all(dir).expect("create target/tmp");
    }
    save_examples_png(png_path, &rows).expect("write examples PNG");
    println!(
        "same strip saved to {} (8-bit grayscale)",
        png_path.display()
    );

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

/// Renders one 28×28 image (784 floats in [0,1]) for terminal inspection.
/// Uses Unicode half blocks (`▀`) with 24-bit ANSI color: each character cell
/// shows two vertical pixels (foreground = top, background = bottom), giving
/// 28 cols × 14 rows at 256 gray levels — the terminal equivalent of
/// matplotlib's `imshow`. Falls back to ASCII art when the terminal does not
/// advertise truecolor (COLORTERM).
fn render_image(pixels: &[f32]) -> String {
    let truecolor = std::env::var("COLORTERM")
        .map(|v| v.contains("truecolor") || v.contains("24bit"))
        .unwrap_or(false);
    if truecolor {
        half_block_art(pixels)
    } else {
        ascii_art(pixels)
    }
}

/// Truecolor half-block rendering: 2 vertical pixels per cell.
fn half_block_art(pixels: &[f32]) -> String {
    let gray = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut out = String::new();
    for y in (0..28).step_by(2) {
        for x in 0..28 {
            let t = gray(pixels[y * 28 + x]);
            let b = gray(pixels[(y + 1) * 28 + x]);
            out.push_str(&format!("\x1b[38;2;{t};{t};{t}m\x1b[48;2;{b};{b};{b}m▀"));
        }
        out.push_str("\x1b[0m\n");
    }
    out
}

/// ASCII-art fallback: dark pixels (low value) = sparse chars, bright = dense.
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

// ── PNG output (zero-dependency, uncompressed DEFLATE) ──────────────────────

/// Saves the inspected examples side by side as one grayscale PNG strip
/// (the terminal figure's file version, for viewing in an image viewer).
fn save_examples_png(path: &std::path::Path, images: &[Vec<f32>]) -> std::io::Result<()> {
    const IMG: usize = 28;
    const GAP: usize = 2;
    let width = images.len() * IMG + images.len().saturating_sub(1) * GAP;
    let mut pixels = vec![0u8; width * IMG];
    for (i, img) in images.iter().enumerate() {
        for y in 0..IMG {
            for x in 0..IMG {
                pixels[y * width + i * (IMG + GAP) + x] =
                    (img[y * IMG + x].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    std::fs::write(path, encode_png_gray(width as u32, IMG as u32, &pixels))
}

/// Encodes 8-bit grayscale pixels as a PNG. Uses "stored" (uncompressed)
/// DEFLATE blocks so no compression library is needed; files are a bit
/// larger, which is irrelevant for a 118×28 strip.
fn encode_png_gray(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let mut crc_input = Vec::with_capacity(4 + data.len());
        crc_input.extend_from_slice(tag);
        crc_input.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    }

    // Raw image data: each scanline prefixed with filter type 0 (none).
    let w = width as usize;
    let mut raw = Vec::with_capacity((w + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        raw.extend_from_slice(&pixels[y * w..(y + 1) * w]);
    }

    // zlib stream: header 0x78 0x01, stored blocks (max 65535 bytes each),
    // then the Adler-32 checksum of the raw data.
    let mut z = vec![0x78, 0x01];
    let n_blocks = raw.len().div_ceil(65535);
    for (i, block) in raw.chunks(65535).enumerate() {
        z.push(u8::from(i + 1 == n_blocks)); // BFINAL, BTYPE=00 (stored)
        z.extend_from_slice(&(block.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        z.extend_from_slice(block);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]); // 8-bit grayscale, no interlace
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &z);
    chunk(&mut png, b"IEND", &[]);
    png
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                crc >> 1 ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + byte as u32) % MOD;
        b = (b + a) % MOD;
    }
    b << 16 | a
}

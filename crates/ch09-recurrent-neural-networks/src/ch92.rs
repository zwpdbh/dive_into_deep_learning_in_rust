//! §9.2 Converting Raw Text into Sequence Data
//! https://d2l.ai/chapter_recurrent-neural-networks/text-sequence.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! Before any RNN: text must become a sequence of TOKEN IDS. The pipeline —
//! normalize → tokenize → build vocabulary → map to ids — is what
//! `d2l_common::text` implements (shared with chapter 10). This module just
//! demonstrates it on the Time Machine corpus, plus the one-hot encoding the
//! scratch RNN (ch95) will use as its input representation:
//!
//!   raw text → "the time machine by h g wells" → ['t','h','e',' ',...]
//!            → vocab {0:<unk>, 1:' ', 2:'e', ...} → [20, 8, 5, 1, ...]
//!
//! No training here — pure data plumbing. Run with: cargo run -p d2l-cli -- ch92

use crate::AdB;
use burn::tensor::{Int, Tensor};
use d2l_common::text as data;

pub fn run() {
    let (corpus, vocab) = data::load_time_machine(&data::time_machine_path())
        .expect("data file missing — see the download instructions in d2l-common/src/text.rs");

    // The book's checks: corpus size, first characters, vocabulary.
    println!("=== §9.2 Time Machine corpus (char level) ===");
    println!("corpus length : {} tokens", corpus.len());
    println!("vocab size    : {}", vocab.len());
    let first: String = corpus[..80]
        .iter()
        .map(|&i| vocab.token(i as usize))
        .collect();
    println!("first 80 chars: {first}");
    let decoded: String = corpus[..30]
        .iter()
        .map(|&i| vocab.token(i as usize))
        .collect();
    println!(
        "first 30 ids  : {:?}\n  decoded as: {decoded}",
        &corpus[..30]
    );

    // Most frequent tokens (vocab order IS frequency order, after <unk>).
    print!("10 most frequent tokens:");
    for i in 1..11.min(vocab.len()) {
        print!(" {:?}", vocab.token(i));
    }
    println!();

    // One-hot: the input encoding of the scratch RNN. Each token id becomes a
    // row of length vocab_size with a single 1 — the book's
    // `F.one_hot(X.T, vocab_size)`.
    let device = Default::default();
    let x = Tensor::<AdB, 2, Int>::from_ints([[corpus[0], corpus[1]]], &device);
    let x_1h: Tensor<AdB, 3, Int> = x.clone().one_hot(vocab.len());
    println!(
        "\none_hot of ids [{}, {}]: {:?} → {:?} (each id → a {}-dim vector)",
        corpus[0],
        corpus[1],
        x.dims(),
        x_1h.dims(),
        vocab.len()
    );
    let row: Vec<f32> = x_1h
        .float()
        .sum_dim(0)
        .sum_dim(1)
        .reshape([vocab.len()])
        .into_data()
        .to_vec()
        .unwrap();
    let nz: Vec<usize> = (0..row.len()).filter(|&i| row[i] > 0.5).collect();
    println!("nonzero positions of the two one-hot rows: {nz:?} (the ids themselves)");
}

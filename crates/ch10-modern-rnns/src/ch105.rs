//! §10.5 Machine Translation and the Dataset
//! https://d2l.ai/chapter_recurrent-modern/machine-translation-and-dataset.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! Language modeling (ch9–ch10.4) has ONE stream of tokens. Translation has
//! TWO: an English source and a French target, paired line by line, of
//! DIFFERENT lengths. The pipeline must therefore add things the LM never
//! needed:
//!
//!   * preprocessing: space before punctuation, lowercase, normalize spaces
//!   * WORD-level tokenization (whitespace split — not chars)
//!   * two Vocabs with reserved tokens <pad>, <bos>, <eos>
//!   * truncate/pad every sequence to a fixed `num_steps` so minibatches are
//!     rectangular, and a per-example `valid_len` (the real token count,
//!     used to MASK the loss — ch107 needs it)
//!
//! NO TRAINING here — this file is the data pipeline demo. Its loader is
//! `pub` because ch107 (seq2seq) reuses it.
//!
//! Data (Tatoeba fra-eng, tab-separated "eng \t fra \t ..." per line, not
//! committed to git): data/fra-eng/fra-eng/fra.txt — only the first two
//! columns are used.
//!
//! Run with: cargo run -p d2l-cli -- ch105

use d2l_common::text::Vocab;
use std::path::PathBuf;

// Hyperparameters — the book's §10.5 values.
const NUM_STEPS: usize = 10; // truncate/pad every sequence to this length
const MIN_FREQ: usize = 2; // drop hapax tokens from the vocab
const RESERVED: [&str; 3] = ["<pad>", "<bos>", "<eos>"];

/// Default location of the dataset (relative to workspace root).
pub fn fra_eng_path() -> PathBuf {
    PathBuf::from("data/fra-eng/fra-eng/fra.txt")
}

/// Everything ch107 needs to train: fixed-length id arrays + valid lengths
/// + the two vocabularies. Plain Vecs — tensors are built per batch.
pub struct NmtData {
    pub src: Vec<Vec<i32>>,      // (N, num_steps) source ids, padded
    pub src_valid_len: Vec<i32>, // (N,) real token counts (incl. <eos>)
    pub tgt: Vec<Vec<i32>>,      // (N, num_steps) target ids, padded
    pub tgt_valid_len: Vec<i32>, // (N,)
    pub src_vocab: Vocab,
    pub tgt_vocab: Vocab,
}

/// Python (d2l): `read_data_nmt` — read the raw TSV file.
pub fn read_data_nmt(path: &std::path::Path) -> std::io::Result<String> {
    std::fs::read_to_string(path)
}

/// Python (d2l):
///   def preprocess_nmt(text):
///       def no_space(char, prev_char):
///           return char in set(',.!?') and prev_char != ' '
///       text = text.replace(' ', ' ').replace(' ', ' ').lower()
///       out = [' ' + char if i > 0 and no_space(char, text[i - 1]) else char
///              for i, char in enumerate(text)]
///       return ''.join(out)
///
/// (The replaces target the narrow no-break space U+202F and the no-break
/// space U+00A0 that Tatoeba uses before French punctuation.)
pub fn preprocess_nmt(text: &str) -> String {
    let text: String = text
        .replace('\u{202f}', " ")
        .replace('\u{a0}', " ")
        .to_lowercase();
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() * 2);
    for (i, &c) in chars.iter().enumerate() {
        let no_space = matches!(c, ',' | '.' | '!' | '?') && i > 0 && chars[i - 1] != ' ';
        if no_space {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

/// Python (d2l): `tokenize_nmt` — whitespace word split; each line is
/// "src \t tgt"; keep at most num_examples pairs (None = all).
pub fn tokenize_nmt(
    text: &str,
    num_examples: Option<usize>,
) -> (Vec<Vec<String>>, Vec<Vec<String>>) {
    let mut source = Vec::new();
    let mut target = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if let Some(n) = num_examples
            && i >= n
        {
            break;
        }
        let mut parts = line.split('\t');
        if let (Some(src), Some(tgt)) = (parts.next(), parts.next()) {
            source.push(src.split_whitespace().map(str::to_string).collect());
            target.push(tgt.split_whitespace().map(str::to_string).collect());
        }
    }
    (source, target)
}

/// Python (d2l): `truncate_pad` — cut or <pad> a token-id line to num_steps.
pub fn truncate_pad(line: &[i32], num_steps: usize, padding_id: i32) -> Vec<i32> {
    let mut out = line[..line.len().min(num_steps)].to_vec();
    out.resize(num_steps, padding_id);
    out
}

/// Python (d2l): `build_array_nmt` — tokens → ids, append <eos>,
/// truncate/pad to num_steps, and compute valid_len (non-<pad> count).
pub fn build_array_nmt(
    lines: &[Vec<String>],
    vocab: &Vocab,
    num_steps: usize,
) -> (Vec<Vec<i32>>, Vec<i32>) {
    let pad = vocab.get("<pad>");
    let eos = vocab.get("<eos>");
    let mut arrays = Vec::with_capacity(lines.len());
    let mut valid_lens = Vec::with_capacity(lines.len());
    for line in lines {
        let mut ids: Vec<i32> = line.iter().map(|t| vocab.get(t)).collect();
        ids.push(eos);
        let ids = truncate_pad(&ids, num_steps, pad);
        valid_lens.push(ids.iter().filter(|&&t| t != pad).count() as i32);
        arrays.push(ids);
    }
    (arrays, valid_lens)
}

/// Python (d2l): `load_data_nmt` — the whole pipeline. The book passes
/// `num_examples=600` for the fast seq2seq demo (default in the book's
/// `load_data_nmt`); pass `None` for the full ~167k pairs.
pub fn load_data_nmt(num_steps: usize, num_examples: Option<usize>) -> std::io::Result<NmtData> {
    let text = preprocess_nmt(&read_data_nmt(&fra_eng_path())?);
    let (source, target) = tokenize_nmt(&text, num_examples);
    let src_vocab = Vocab::new(&source, MIN_FREQ, &RESERVED);
    let tgt_vocab = Vocab::new(&target, MIN_FREQ, &RESERVED);
    let (src, src_valid_len) = build_array_nmt(&source, &src_vocab, num_steps);
    let (tgt, tgt_valid_len) = build_array_nmt(&target, &tgt_vocab, num_steps);
    Ok(NmtData {
        src,
        src_valid_len,
        tgt,
        tgt_valid_len,
        src_vocab,
        tgt_vocab,
    })
}

pub fn run() {
    println!("=== §10.5 Machine translation dataset (fra-eng) — pipeline demo ===");

    // Raw → preprocessed text.
    let raw = read_data_nmt(&fra_eng_path()).expect("data file missing — see the header above");
    let text = preprocess_nmt(&raw);
    println!(
        "raw text         : {} chars, e.g. {:?}",
        raw.len(),
        &raw[..raw.floor_char_boundary(75)]
    );
    println!(
        "preprocessed     : {} chars, e.g. {:?}",
        text.len(),
        &text[..text.floor_char_boundary(71)]
    );

    // Full tokenization (no num_examples limit for the dataset demo).
    let (source, target) = tokenize_nmt(&text, None);
    println!("\ntokenized pairs  : {}", source.len());
    println!("source[0..3]     : {:?}", &source[..3]);
    println!("target[0..3]     : {:?}", &target[..3]);

    // Word-level vocabs with reserved tokens (index 0 is <unk>, then
    // <pad>=1, <bos>=2, <eos>=3).
    let src_vocab = Vocab::new(&source, MIN_FREQ, &RESERVED);
    let tgt_vocab = Vocab::new(&target, MIN_FREQ, &RESERVED);
    println!(
        "\nsrc vocab size   : {} (min_freq={MIN_FREQ}, reserved {RESERVED:?})",
        src_vocab.len()
    );
    println!("tgt vocab size   : {}", tgt_vocab.len());

    // build_array_nmt on ALL pairs (the demo) and on one example, decoded.
    let (src_arr, src_len) = build_array_nmt(&source, &src_vocab, NUM_STEPS);
    let (tgt_arr, tgt_len) = build_array_nmt(&target, &tgt_vocab, NUM_STEPS);
    println!(
        "\narrays           : src ({}, {NUM_STEPS}) + valid_len ({}),",
        src_arr.len(),
        src_len.len()
    );
    println!(
        "                   tgt ({}, {NUM_STEPS}) + valid_len ({})",
        tgt_arr.len(),
        tgt_len.len()
    );
    println!(
        "src[0] ids       : {:?}  valid_len {}",
        src_arr[0], src_len[0]
    );
    println!(
        "tgt[0] ids       : {:?}  valid_len {}",
        tgt_arr[0], tgt_len[0]
    );
    let decode = |ids: &[i32], vocab: &Vocab| {
        ids.iter()
            .map(|&i| vocab.token(i as usize))
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!("decoded src[0]   : {}", decode(&src_arr[0], &src_vocab));
    println!("decoded tgt[0]   : {}", decode(&tgt_arr[0], &tgt_vocab));

    println!("\nNote the truncation: every pair is forced to {NUM_STEPS} tokens so");
    println!("batches are rectangular; valid_len remembers the true length and");
    println!("ch107 uses it to mask padding out of the loss.");
}

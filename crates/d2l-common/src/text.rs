//! §9.2 Converting Raw Text into Sequence Data — tokenization and vocabulary.
//!
//! Python (d2l):
//!   lines  = read_time_machine()            # non-letters → ' ', lowercase
//!   tokens = tokenize(lines, 'char')        # list of token-lists, one per line
//!   vocab  = Vocab(tokens)                  # <unk> + reserved, then by frequency
//!   corpus = [vocab[t] for line in tokens for t in line]   # flat id stream
//!
//! Used by both RNN chapters: chapter 9/10 language models consume the
//! char-level Time Machine corpus; chapter 10's MT section (ch105) reuses
//! `Vocab` at word level with reserved tokens (<pad>, <bos>, <eos>).
//!
//! Time Machine data file (not committed to git — `/data` is in .gitignore):
//!   mkdir -p data/time-machine && cd data/time-machine
//!   curl -fsSL -o timemachine.txt \
//!     https://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Default location of the corpus (relative to workspace root, which is where
/// `cargo run` executes).
pub fn time_machine_path() -> PathBuf {
    PathBuf::from("data/time-machine/timemachine.txt")
}

/// The book's vocabulary: index 0 is always `<unk>`, then reserved tokens,
/// then corpus tokens sorted by descending frequency (ties broken by first
/// appearance — the book's `collections.Counter` order).
pub struct Vocab {
    idx_to_token: Vec<String>,
    token_to_idx: HashMap<String, usize>,
}

impl Vocab {
    /// Python (d2l): `Vocab(tokens, min_freq, reserved_tokens)` where `tokens`
    /// is a list of lines, each a list of token strings.
    pub fn new(lines: &[Vec<String>], min_freq: usize, reserved_tokens: &[&str]) -> Self {
        // Count frequencies in first-appearance order.
        let mut order: Vec<String> = Vec::new();
        let mut freq: HashMap<String, usize> = HashMap::new();
        for line in lines {
            for token in line {
                if !freq.contains_key(token) {
                    order.push(token.clone());
                }
                *freq.entry(token.clone()).or_insert(0) += 1;
            }
        }
        // Stable sort by descending frequency (stable ⇒ ties keep first-appearance order).
        order.sort_by(|a, b| freq[b].cmp(&freq[a]));

        let mut idx_to_token: Vec<String> = vec!["<unk>".to_string()];
        idx_to_token.extend(reserved_tokens.iter().map(|s| s.to_string()));
        idx_to_token.extend(
            order
                .into_iter()
                .filter(|t| freq[t] >= min_freq && !reserved_tokens.contains(&t.as_str())),
        );
        let token_to_idx = idx_to_token
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i))
            .collect();
        Self {
            idx_to_token,
            token_to_idx,
        }
    }

    pub fn len(&self) -> usize {
        self.idx_to_token.len()
    }

    /// token → index; unknown tokens map to 0 (`<unk>`), like the book's
    /// `Vocab.__getitem__`.
    pub fn get(&self, token: &str) -> i32 {
        *self.token_to_idx.get(token).unwrap_or(&0) as i32
    }

    /// index → token.
    pub fn token(&self, idx: usize) -> &str {
        &self.idx_to_token[idx]
    }
}

/// The book's char-level tokenizer: each line becomes a list of 1-char tokens.
pub fn tokenize_char(lines: &[String]) -> Vec<Vec<String>> {
    lines
        .iter()
        .filter(|l| !l.is_empty())
        .map(|l| l.chars().map(|c| c.to_string()).collect())
        .collect()
}

/// The book's `read_time_machine`: every run of non-letters becomes a single
/// space, then strip + lowercase. Equivalent to
/// `re.sub('[^A-Za-z]+', ' ', line).strip().lower()`.
fn normalize_line(line: &str) -> String {
    let mut out = String::new();
    for c in line.chars() {
        if c.is_ascii_alphabetic() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with(' ') && !out.is_empty() {
            out.push(' ');
        }
    }
    out.trim_end().to_string()
}

/// Loads the Time Machine corpus as a flat stream of token ids (char level),
/// the book's `load_corpus_time_machine`.
pub fn load_time_machine(path: &Path) -> std::io::Result<(Vec<i32>, Vocab)> {
    let raw = std::fs::read_to_string(path)?;
    let lines: Vec<String> = raw.lines().map(normalize_line).collect();
    let tokens = tokenize_char(&lines);
    let vocab = Vocab::new(&tokens, 0, &[]);
    let corpus: Vec<i32> = tokens
        .iter()
        .flat_map(|line| line.iter().map(|t| vocab.get(t)))
        .collect();
    Ok((corpus, vocab))
}

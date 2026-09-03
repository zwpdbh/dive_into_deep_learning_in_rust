//! §10.4 Bidirectional Recurrent Neural Networks
//! https://d2l.ai/chapter_recurrent-modern/bi-rnn.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT — AND THE BOOK'S BIG WARNING
//! ══════════════════════════════════════════════════════════════════════════
//! A bidirectional RNN runs TWO recurrent layers over the same input: one
//! forward in time, one backward, and concatenates their hidden states:
//!
//!   →H_t = f(X_t, →H_{t−1})          forward layer
//!   ←H_t = g(X_t, ←H_{t+1})          reverse layer
//!   O_t  = [→H_t ; ←H_t]·W + b       output mixes PAST and FUTURE
//!
//! ⚠ THE BOOK'S CAVEAT, WHICH THIS FILE DEMONSTRATES ON PURPOSE:
//! a BiRNN is WRONG for language modeling. Predicting the next char with a
//! hidden state that has already SEEN the next char is peeking at the
//! future — the LM task becomes trivially leaky, the gradients degenerate,
//! and training is slow with poor perplexity (the book: "the bidirectional
//! LSTM is very slow to train and shows poor perplexity"). BiRNNs are for
//! ENCODING complete sequences — fill-in-the-blank, token tagging, the
//! encoder of a seq2seq model (§10.7's encoder is where RNNs encode).
//!
//! The book shows NO code for this section; here we deliberately train a
//! BiLSTM as a char LM anyway (through the same CharLm contract) so the
//! warning is VISIBLE in the perplexity trace.
//!
//! ⚠ BURN NOTES: `burn::nn::BiLstm` (`BiLstmConfig::new(d_input, d_hidden,
//! bias)`) returns `(output (B,T,2·hidden), LstmState<B,3>)` — the state is
//! RANK 3: [2, batch, hidden], stacking [forward ; reverse] final states.
//! `begin_state` builds the stacked zeros; `detach_state` detaches both.
//!
//! Run with: cargo run -p d2l-cli -- ch104

use crate::AdB;
use burn::module::Module;
use burn::nn::{BiLstm, BiLstmConfig, Linear, LinearConfig, LstmState};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Int, Tensor};
use d2l_common::lm::{CharLm, LmTrainer};
use d2l_common::text as data;

// Hyperparameters — the book gives none for §10.4 (no training demo there);
// we mirror the other concise sections so results are comparable.
const NUM_EPOCHS: usize = 500;
const BATCH_SIZE: usize = 32;
const NUM_STEPS: usize = 32;
const LR: f64 = 1.0;
const NUM_HIDDENS: usize = 256;

/// The book has no model here — this is the deliberate "wrong tool for the
/// job" demo: BiLstm as a next-char predictor.
#[derive(Module, Debug)]
struct BiLstmLm<B: Backend> {
    vocab_size: usize,
    num_hiddens: usize,
    bilstm: BiLstm<B>,
    head: Linear<B>, // 2·hidden → vocab: both directions concatenated
}

impl<B: Backend> BiLstmLm<B> {
    fn init(vocab_size: usize, device: &Device<B>) -> Self {
        Self {
            vocab_size,
            num_hiddens: NUM_HIDDENS,
            bilstm: BiLstmConfig::new(vocab_size, NUM_HIDDENS, true).init(device),
            head: LinearConfig::new(2 * NUM_HIDDENS, vocab_size).init(device),
        }
    }
}

impl<B: Backend> CharLm<B> for BiLstmLm<B> {
    /// Rank-3 stacked state: [2, batch, hidden] = [forward ; reverse].
    type State = LstmState<B, 3>;

    fn begin_state(&self, batch_size: usize, device: &Device<B>) -> Self::State {
        let zeros = || Tensor::zeros([2, batch_size, self.num_hiddens], device);
        LstmState::new(zeros(), zeros())
    }

    fn forward_lm(&self, x: Tensor<B, 2, Int>, state: Self::State) -> (Tensor<B, 2>, Self::State) {
        let [batch, steps] = x.dims();
        let xs = x.one_hot(self.vocab_size).float(); // (B,T,V)
        // out mixes both directions per timestep: (B,T,2·H). At step t the
        // reverse half encodes x_{t..T} — i.e. THE FUTURE. Wrong for an LM!
        let (out, state) = self.bilstm.forward(xs, Some(state));
        let logits = self
            .head
            .forward(out.reshape([batch * steps, 2 * self.num_hiddens]));
        (logits, state)
    }

    fn detach_state(state: &Self::State) -> Self::State {
        LstmState::new(state.cell.clone().detach(), state.hidden.clone().detach())
    }
}

pub fn run() {
    let (corpus, vocab) = data::load_time_machine(&data::time_machine_path())
        .expect("data file missing — see the instructions in d2l-common/src/text.rs");
    let device = Device::<AdB>::default();

    println!("=== §10.4 BiLSTM as a char LM — the book's WARNING, demonstrated ===");
    println!("!! A bidirectional RNN PEEKS AT THE FUTURE: at step t the reverse");
    println!("!! direction has already read the tokens it should be predicting.");
    println!("!! The book trains this once only to show it is slow with POOR");
    println!("!! perplexity. BiRNNs encode complete sequences; they do not generate.");
    println!(
        "\ncorpus {} chars, vocab {}, hidden {NUM_HIDDENS} per direction, BPTT window {NUM_STEPS}",
        corpus.len(),
        vocab.len()
    );
    println!("SGD lr={LR} + grad clipping(1.0), batch {BATCH_SIZE}, {NUM_EPOCHS} epochs\n");

    let model = BiLstmLm::<AdB>::init(vocab.len(), &device);
    let trainer = LmTrainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_num_steps(NUM_STEPS)
        .with_lr(LR);
    trainer.fit(model, &corpus, &vocab, &device);

    println!("\nExpected outcome (the book's point): training is slow and the");
    println!("perplexity stays poor compared with ch101's unidirectional LSTM.");
    println!("The right use of a BiRNN: ENCODING a full sequence into per-token");
    println!("features (tagging, fill-in-the-blank) — e.g. the encoder side of");
    println!("§10.7's seq2seq (see ch107).");
}

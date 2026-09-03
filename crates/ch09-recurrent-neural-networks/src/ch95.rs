//! §9.5 Recurrent Neural Network Implementation from Scratch
//! https://d2l.ai/chapter_recurrent-neural-networks/rnn-scratch.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! An RNN is just a linear layer applied TWICE per step — once to the input,
//! once to the previous hidden state — with a tanh:
//!
//!   H_t = tanh(X_t·W_xh + H_{t−1}·W_hh + b_h)      (B,hidden)
//!   O_t = H_t·W_hq + b_q                            (B,vocab) — per-step logits
//!
//! Everything here is hand-written: five raw `Param` tensors, one-hot inputs,
//! an explicit loop over the time axis. The training loop (truncated BPTT,
//! gradient clipping, perplexity, sampling) is shared in `d2l_common::lm` —
//! this file only implements the `CharLm` contract, exactly like ch76's
//! LeNet only implemented `ImageClassifier`.
//!
//! Run with: cargo run -p d2l-cli -- ch95

use crate::AdB;
use burn::module::{Module, Param};
use burn::nn::Initializer;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Int, Tensor};
use d2l_common::lm::{CharLm, LmTrainer};
use d2l_common::text as data;

// Hyperparameters — the book's values.
const NUM_EPOCHS: usize = 500;
const BATCH_SIZE: usize = 32;
const NUM_STEPS: usize = 32; // the truncated-BPTT window
const LR: f64 = 1.0; // high lr is safe BECAUSE of gradient clipping
const NUM_HIDDENS: usize = 512;

/// Python (d2l):
///   class RNNModelScratch:
///       def __init__(self, vocab_size, num_hiddens):
///           self.W_xh = init_params((vocab_size, num_hiddens))   # normal σ=0.01
///           self.W_hh = init_params((num_hiddens, num_hiddens))
///           self.b_h  = zeros(num_hiddens)
///           self.W_hq = init_params((num_hiddens, vocab_size))
///           self.b_q  = zeros(vocab_size)
///
/// Five raw parameter tensors — ch56's from-scratch pattern, recurrent.
#[derive(Module, Debug)]
struct RnnScratch<B: Backend> {
    vocab_size: usize,
    num_hiddens: usize,
    w_xh: Param<Tensor<B, 2>>, // input → hidden
    w_hh: Param<Tensor<B, 2>>, // hidden → hidden (the recurrence)
    b_h: Param<Tensor<B, 1>>,
    w_hq: Param<Tensor<B, 2>>, // hidden → logits
    b_q: Param<Tensor<B, 1>>,
}

impl<B: Backend> RnnScratch<B> {
    fn init(vocab_size: usize, device: &Device<B>) -> Self {
        let normal = |shape: [usize; 2]| {
            Initializer::Normal {
                mean: 0.0,
                std: 0.01,
            }
            .init(shape, device)
        };
        Self {
            vocab_size,
            num_hiddens: NUM_HIDDENS,
            w_xh: normal([vocab_size, NUM_HIDDENS]),
            w_hh: normal([NUM_HIDDENS, NUM_HIDDENS]),
            b_h: Initializer::Zeros.init([NUM_HIDDENS], device),
            w_hq: normal([NUM_HIDDENS, vocab_size]),
            b_q: Initializer::Zeros.init([vocab_size], device),
        }
    }
}

impl<B: Backend> CharLm<B> for RnnScratch<B> {
    /// The RNN state is a single tensor: H, shape (batch, hidden).
    type State = Tensor<B, 2>;

    fn begin_state(&self, batch_size: usize, device: &Device<B>) -> Self::State {
        Tensor::zeros([batch_size, self.num_hiddens], device)
    }

    /// Python (d2l) — time-major there; batch-first here:
    ///   X = F.one_hot(inputs.T, vocab_size)  # (T,B,V)   ours: (B,T,V)
    ///   for X_t in X:                        # X_t: (B,V)
    ///       H = tanh(X_t @ W_xh + H @ W_hh + b_h)
    ///       outputs.append(H @ W_hq + b_q)
    ///   return cat(outputs), (H,)
    fn forward_lm(&self, x: Tensor<B, 2, Int>, state: Self::State) -> (Tensor<B, 2>, Self::State) {
        let [batch, steps] = x.dims();
        let v = self.vocab_size;
        // One-hot the ids: (B,T) → (B,T,V) float — the input encoding.
        let xs: Tensor<B, 3> = x.one_hot(v).float();

        let mut h = state;
        let mut outs = Vec::with_capacity(steps);
        // Burn broadcasts only across equal ranks: (H,) → (1,H) first.
        let b_h = self.b_h.val().reshape([1, self.num_hiddens]);
        let b_q = self.b_q.val().reshape([1, self.vocab_size]);
        for t in 0..steps {
            let x_t = xs.clone().narrow(1, t, 1).reshape([batch, v]);
            h = (x_t.matmul(self.w_xh.val()) + h.matmul(self.w_hh.val()) + b_h.clone()).tanh();
            outs.push(h.clone().matmul(self.w_hq.val()) + b_q.clone());
        }
        // (B,T,V) → (B·T, V): row-major over batch then time, matching the
        // trainer's targets y.reshape([B·T]).
        let logits: Tensor<B, 2> = Tensor::<B, 2>::stack::<3>(outs, 1).reshape([batch * steps, v]);
        (logits, h)
    }

    /// Cut the gradient graph at the batch boundary (keep the values).
    fn detach_state(state: &Self::State) -> Self::State {
        state.clone().detach()
    }
}

pub fn run() {
    let (corpus, vocab) = data::load_time_machine(&data::time_machine_path())
        .expect("data file missing — see the instructions in d2l-common/src/text.rs");
    let device = Device::<AdB>::default();

    println!("=== §9.5 RNN from scratch on Time Machine ===");
    println!(
        "corpus {} chars, vocab {}, hidden {NUM_HIDDENS}, BPTT window {NUM_STEPS}",
        corpus.len(),
        vocab.len()
    );
    println!("SGD lr={LR} + grad clipping(1.0), batch {BATCH_SIZE}, {NUM_EPOCHS} epochs\n");

    let model = RnnScratch::<AdB>::init(vocab.len(), &device);
    let trainer = LmTrainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_num_steps(NUM_STEPS)
        .with_lr(LR);
    trainer.fit(model, &corpus, &vocab, &device);

    println!(
        "\nPerplexity should fall from ~{:.0} (uniform over vocab) toward 1.x.",
        vocab.len() as f64
    );
    println!("Compare with ch96: same architecture via burn::nn::Rnn.");
}

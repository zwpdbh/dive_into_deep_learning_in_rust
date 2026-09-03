//! §10.1 Long Short-Term Memory (LSTM)
//! https://d2l.ai/chapter_recurrent-modern/lstm.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! The vanilla RNN of §9.5 has ONE state; the LSTM has TWO — a hidden state
//! H (what the model outputs) and a memory CELL C (a slow-moving conveyor
//! belt for long-range information). Three sigmoid gates control the cell:
//!
//!   I_t = σ(X_t·W_xi + H·W_hi + b_i)    input gate  — how much to write
//!   F_t = σ(X_t·W_xf + H·W_hf + b_f)    forget gate — how much to keep
//!   O_t = σ(X_t·W_xo + H·W_ho + b_o)    output gate — how much to read
//!   G_t = tanh(X_t·W_xc + H·W_hc + b_c) candidate memory
//!   C_t = F_t ⊙ C_{t−1} + I_t ⊙ G_t     cell update (additive — long memory!)
//!   H_t = O_t ⊙ tanh(C_t)               hidden output
//!
//! Two models, same CharLm contract as ch95/ch96:
//!   LstmScratch — 14 raw Param tensors, explicit time loop, hand-written gates
//!   LstmLm      — burn::nn::Lstm + Linear head (~5 lines of model code)
//!
//! ⚠ BURN NOTES: `Lstm`/`LstmConfig`/`LstmState` are re-exported flat under
//! `burn::nn`; `Lstm::forward(x: (B,T,V), Option<LstmState<B,2>>)` returns
//! `(output (B,T,H), LstmState)`; `LstmState { cell, hidden }`, built with
//! `LstmState::new(cell, hidden)`. Burn broadcasts only across equal ranks,
//! so scratch biases (H,) are reshaped to (1,H) before adding — see ch95.
//!
//! Run with: cargo run -p d2l-cli -- ch101

use crate::AdB;
use burn::module::{Module, Param};
use burn::nn::{Initializer, Linear, LinearConfig, Lstm, LstmConfig, LstmState};
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Int, Tensor};
use d2l_common::lm::{CharLm, LmTrainer};
use d2l_common::text as data;

// Hyperparameters — the book's §10.1 values.
const NUM_EPOCHS: usize = 500;
const BATCH_SIZE: usize = 32;
const NUM_STEPS: usize = 32; // the truncated-BPTT window
const NUM_HIDDENS_SCRATCH: usize = 512; // scratch model (book: num_hiddens=512, lr=1)
const LR_SCRATCH: f64 = 1.0;
const NUM_HIDDENS_CONCISE: usize = 256; // concise model (book: num_hiddens=256, lr=2)
const LR_CONCISE: f64 = 2.0;

/// Python (d2l):
///   def get_lstm_params(vocab_size, num_hiddens):
///       normal = lambda shape: torch.randn(shape) * 0.01
///       three = lambda: (normal((vocab_size, num_hiddens)),
///                        normal((num_hiddens, num_hiddens)),
///                        torch.zeros(num_hiddens))
///       W_xi, W_hi, b_i = three()  # input gate
///       W_xf, W_hf, b_f = three()  # forget gate
///       W_xo, W_ho, b_o = three()  # output gate
///       W_xc, W_hc, b_c = three()  # candidate memory cell
///       W_hq, b_q = normal((num_hiddens, vocab_size)), torch.zeros(vocab_size)
///
/// ch95's from-scratch pattern, but FOUR gates and a two-part state.
#[derive(Module, Debug)]
struct LstmScratch<B: Backend> {
    vocab_size: usize,
    num_hiddens: usize,
    w_xi: Param<Tensor<B, 2>>, // input gate: input → hidden
    w_hi: Param<Tensor<B, 2>>, // input gate: hidden → hidden
    b_i: Param<Tensor<B, 1>>,
    w_xf: Param<Tensor<B, 2>>, // forget gate
    w_hf: Param<Tensor<B, 2>>,
    b_f: Param<Tensor<B, 1>>,
    w_xo: Param<Tensor<B, 2>>, // output gate
    w_ho: Param<Tensor<B, 2>>,
    b_o: Param<Tensor<B, 1>>,
    w_xc: Param<Tensor<B, 2>>, // candidate memory
    w_hc: Param<Tensor<B, 2>>,
    b_c: Param<Tensor<B, 1>>,
    w_hq: Param<Tensor<B, 2>>, // hidden → logits
    b_q: Param<Tensor<B, 1>>,
}

impl<B: Backend> LstmScratch<B> {
    fn init(vocab_size: usize, device: &Device<B>) -> Self {
        let normal = |shape: [usize; 2]| {
            Initializer::Normal {
                mean: 0.0,
                std: 0.01,
            }
            .init(shape, device)
        };
        let h = NUM_HIDDENS_SCRATCH;
        let v = vocab_size;
        Self {
            vocab_size: v,
            num_hiddens: h,
            w_xi: normal([v, h]),
            w_hi: normal([h, h]),
            b_i: Initializer::Zeros.init([h], device),
            w_xf: normal([v, h]),
            w_hf: normal([h, h]),
            b_f: Initializer::Zeros.init([h], device),
            w_xo: normal([v, h]),
            w_ho: normal([h, h]),
            b_o: Initializer::Zeros.init([h], device),
            w_xc: normal([v, h]),
            w_hc: normal([h, h]),
            b_c: Initializer::Zeros.init([h], device),
            w_hq: normal([h, v]),
            b_q: Initializer::Zeros.init([v], device),
        }
    }
}

impl<B: Backend> CharLm<B> for LstmScratch<B> {
    /// The LSTM state is a PAIR: (cell C, hidden H), each (batch, hidden).
    type State = (Tensor<B, 2>, Tensor<B, 2>);

    fn begin_state(&self, batch_size: usize, device: &Device<B>) -> Self::State {
        (
            Tensor::zeros([batch_size, self.num_hiddens], device),
            Tensor::zeros([batch_size, self.num_hiddens], device),
        )
    }

    /// Python (d2l) — time-major there; batch-first here:
    ///   for X in inputs:                       # X: (B,V)
    ///       I = sigmoid(X @ W_xi + H @ W_hi + b_i)
    ///       F = sigmoid(X @ W_xf + H @ W_hf + b_f)
    ///       O = sigmoid(X @ W_xo + H @ W_ho + b_o)
    ///       C_tilda = tanh(X @ W_xc + H @ W_hc + b_c)
    ///       C = F * C + I * C_tilda
    ///       H = O * tanh(C)
    ///       Y = H @ W_hq + b_q
    fn forward_lm(&self, x: Tensor<B, 2, Int>, state: Self::State) -> (Tensor<B, 2>, Self::State) {
        let [batch, steps] = x.dims();
        let v = self.vocab_size;
        let h = self.num_hiddens;
        // One-hot the ids: (B,T) → (B,T,V) float — the input encoding.
        let xs: Tensor<B, 3> = x.one_hot(v).float();

        // Burn broadcasts only across equal ranks: (H,) → (1,H) first.
        let b_i = self.b_i.val().reshape([1, h]);
        let b_f = self.b_f.val().reshape([1, h]);
        let b_o = self.b_o.val().reshape([1, h]);
        let b_c = self.b_c.val().reshape([1, h]);
        let b_q = self.b_q.val().reshape([1, v]);

        let (mut c, mut h) = state;
        let mut outs = Vec::with_capacity(steps);
        for t in 0..steps {
            let x_t = xs.clone().narrow(1, t, 1).reshape([batch, v]);
            let i = sigmoid(
                x_t.clone().matmul(self.w_xi.val())
                    + h.clone().matmul(self.w_hi.val())
                    + b_i.clone(),
            );
            let f = sigmoid(
                x_t.clone().matmul(self.w_xf.val())
                    + h.clone().matmul(self.w_hf.val())
                    + b_f.clone(),
            );
            let o = sigmoid(
                x_t.clone().matmul(self.w_xo.val())
                    + h.clone().matmul(self.w_ho.val())
                    + b_o.clone(),
            );
            let g = (x_t.matmul(self.w_xc.val()) + h.matmul(self.w_hc.val()) + b_c.clone()).tanh();
            c = f * c + i * g; // the additive cell update — why LSTMs remember
            h = o * c.clone().tanh();
            outs.push(h.clone().matmul(self.w_hq.val()) + b_q.clone());
        }
        // (B,T,V) → (B·T, V): row-major over batch then time, matching the
        // trainer's targets y.reshape([B·T]).
        let logits: Tensor<B, 2> = Tensor::<B, 2>::stack::<3>(outs, 1).reshape([batch * steps, v]);
        (logits, (c, h))
    }

    /// Cut the gradient graph at the batch boundary (keep the values) —
    /// BOTH parts of the state.
    fn detach_state(state: &Self::State) -> Self::State {
        (state.0.clone().detach(), state.1.clone().detach())
    }
}

/// Python (d2l):
///   lstm_layer = nn.LSTM(vocab_size, num_hiddens)   # 256
///   model = d2l.RNNModel(lstm_layer, len(vocab))    # LSTM + LazyLinear head
///
/// The same RNNModel shape as ch96 — Burn's Lstm drops in for Rnn; only the
/// state is now a (cell, hidden) pair instead of a single tensor.
#[derive(Module, Debug)]
struct LstmLm<B: Backend> {
    vocab_size: usize,
    num_hiddens: usize,
    lstm: Lstm<B>,
    head: Linear<B>,
}

impl<B: Backend> LstmLm<B> {
    fn init(vocab_size: usize, device: &Device<B>) -> Self {
        Self {
            vocab_size,
            num_hiddens: NUM_HIDDENS_CONCISE,
            lstm: LstmConfig::new(vocab_size, NUM_HIDDENS_CONCISE, true).init(device),
            head: LinearConfig::new(NUM_HIDDENS_CONCISE, vocab_size).init(device),
        }
    }
}

impl<B: Backend> CharLm<B> for LstmLm<B> {
    type State = LstmState<B, 2>;

    fn begin_state(&self, batch_size: usize, device: &Device<B>) -> Self::State {
        let zeros = || Tensor::zeros([batch_size, self.num_hiddens], device);
        LstmState::new(zeros(), zeros()) // (cell, hidden)
    }

    fn forward_lm(&self, x: Tensor<B, 2, Int>, state: Self::State) -> (Tensor<B, 2>, Self::State) {
        let [batch, steps] = x.dims();
        let xs = x.one_hot(self.vocab_size).float(); // (B,T,V), like the scratch model
        let (out, state) = self.lstm.forward(xs, Some(state)); // (B,T,H), (cell, hidden)
        let logits = self
            .head
            .forward(out.reshape([batch * steps, self.num_hiddens]));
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

    println!("=== §10.1 LSTM on Time Machine (scratch, then concise) ===");
    println!(
        "corpus {} chars, vocab {}, BPTT window {NUM_STEPS}",
        corpus.len(),
        vocab.len()
    );

    println!("\n--- LstmScratch: 14 raw Params, hand-written gates ---");
    println!(
        "hidden {NUM_HIDDENS_SCRATCH}, SGD lr={LR_SCRATCH} + grad clipping(1.0), batch {BATCH_SIZE}, {NUM_EPOCHS} epochs"
    );
    let model = LstmScratch::<AdB>::init(vocab.len(), &device);
    let trainer = LmTrainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_num_steps(NUM_STEPS)
        .with_lr(LR_SCRATCH);
    trainer.fit(model, &corpus, &vocab, &device);

    println!("\n--- LstmLm: burn::nn::Lstm + Linear head ---");
    println!(
        "hidden {NUM_HIDDENS_CONCISE}, SGD lr={LR_CONCISE} + grad clipping(1.0), batch {BATCH_SIZE}, {NUM_EPOCHS} epochs"
    );
    let model = LstmLm::<AdB>::init(vocab.len(), &device);
    let trainer = LmTrainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_num_steps(NUM_STEPS)
        .with_lr(LR_CONCISE);
    trainer.fit(model, &corpus, &vocab, &device);

    println!("\nCompare with ch95/ch96: the LSTM's additive cell state gives it");
    println!("longer memory than the vanilla RNN — perplexity falls faster and");
    println!("lower at the same window. The scratch and concise models are the");
    println!("same architecture; only the amount of hand-written code differs.");
}

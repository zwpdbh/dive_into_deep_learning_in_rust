//! §10.2 Gated Recurrent Units (GRU)
//! https://d2l.ai/chapter_recurrent-modern/gru.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! The GRU is a streamlined LSTM: no separate cell state, only the hidden
//! state H, and TWO gates instead of three:
//!
//!   R_t = σ(X_t·W_xr + H·W_hr + b_r)          reset gate
//!   Z_t = σ(X_t·W_xz + H·W_hz + b_z)          update gate
//!   H̃_t = tanh(X_t·W_xh + (R_t ⊙ H)·W_hh + b_h)  candidate hidden state
//!   H_t = Z_t ⊙ H_{t−1} + (1 − Z_t) ⊙ H̃_t     convex interpolation
//!
//! The reset gate controls how much of the OLD state enters the candidate;
//! the update gate blends old state and candidate — Z≈1 keeps the old state
//! verbatim (an additive skip, like the LSTM's cell update).
//!
//! Two models, same CharLm contract: GruScratch (9 raw Param tensors +
//! explicit time loop) and GruLm (burn::nn::Gru + Linear head).
//!
//! ⚠ BURN 0.21 GOTCHA: `Gru::forward(x: (B,T,V), state: Option<Tensor<B,2>>)`
//! returns ONLY the output (B,T,H) — the final hidden state is NOT returned
//! (unlike `Lstm::forward`, which returns an `LstmState`). But the GRU output
//! IS the per-timestep hidden sequence, so the state to carry forward is
//! just the last timestep: `out.narrow(1, T−1, 1).reshape([B, H])`.
//!
//! Run with: cargo run -p d2l-cli -- ch102

use crate::AdB;
use burn::module::{Module, Param};
use burn::nn::{Gru, GruConfig, Initializer, Linear, LinearConfig};
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Int, Tensor};
use d2l_common::lm::{CharLm, LmTrainer};
use d2l_common::text as data;

// Hyperparameters — the book's §10.2 values.
const NUM_EPOCHS: usize = 500;
const BATCH_SIZE: usize = 32;
const NUM_STEPS: usize = 32; // the truncated-BPTT window
const NUM_HIDDENS_SCRATCH: usize = 512; // scratch model (book: num_hiddens=512, lr=1)
const LR_SCRATCH: f64 = 1.0;
const NUM_HIDDENS_CONCISE: usize = 256; // concise model (book: num_hiddens=256)
const LR_CONCISE: f64 = 1.0;

/// Python (d2l):
///   def get_gru_params(vocab_size, num_hiddens):
///       normal = lambda shape: torch.randn(shape) * 0.01
///       three = lambda: (normal((vocab_size, num_hiddens)),
///                        normal((num_hiddens, num_hiddens)),
///                        torch.zeros(num_hiddens))
///       W_xr, W_hr, b_r = three()  # reset gate
///       W_xz, W_hz, b_z = three()  # update gate
///       W_xh, W_hh, b_h = three()  # candidate hidden state
///       W_hq, b_q = normal((num_hiddens, vocab_size)), torch.zeros(vocab_size)
#[derive(Module, Debug)]
struct GruScratch<B: Backend> {
    vocab_size: usize,
    num_hiddens: usize,
    w_xr: Param<Tensor<B, 2>>, // reset gate: input → hidden
    w_hr: Param<Tensor<B, 2>>, // reset gate: hidden → hidden
    b_r: Param<Tensor<B, 1>>,
    w_xz: Param<Tensor<B, 2>>, // update gate
    w_hz: Param<Tensor<B, 2>>,
    b_z: Param<Tensor<B, 1>>,
    w_xh: Param<Tensor<B, 2>>, // candidate hidden state
    w_hh: Param<Tensor<B, 2>>,
    b_h: Param<Tensor<B, 1>>,
    w_hq: Param<Tensor<B, 2>>, // hidden → logits
    b_q: Param<Tensor<B, 1>>,
}

impl<B: Backend> GruScratch<B> {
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
            w_xr: normal([v, h]),
            w_hr: normal([h, h]),
            b_r: Initializer::Zeros.init([h], device),
            w_xz: normal([v, h]),
            w_hz: normal([h, h]),
            b_z: Initializer::Zeros.init([h], device),
            w_xh: normal([v, h]),
            w_hh: normal([h, h]),
            b_h: Initializer::Zeros.init([h], device),
            w_hq: normal([h, v]),
            b_q: Initializer::Zeros.init([v], device),
        }
    }
}

impl<B: Backend> CharLm<B> for GruScratch<B> {
    /// The GRU state is a single tensor: H, shape (batch, hidden) — no cell.
    type State = Tensor<B, 2>;

    fn begin_state(&self, batch_size: usize, device: &Device<B>) -> Self::State {
        Tensor::zeros([batch_size, self.num_hiddens], device)
    }

    /// Python (d2l) — time-major there; batch-first here:
    ///   for X in inputs:
    ///       R = sigmoid(X @ W_xr + H @ W_hr + b_r)
    ///       Z = sigmoid(X @ W_xz + H @ W_hz + b_z)
    ///       H_tilda = tanh(X @ W_xh + (R * H) @ W_hh + b_h)
    ///       H = Z * H + (1 - Z) * H_tilda
    ///       Y = H @ W_hq + b_q
    fn forward_lm(&self, x: Tensor<B, 2, Int>, state: Self::State) -> (Tensor<B, 2>, Self::State) {
        let [batch, steps] = x.dims();
        let v = self.vocab_size;
        let h = self.num_hiddens;
        let xs: Tensor<B, 3> = x.one_hot(v).float();

        // Burn broadcasts only across equal ranks: (H,) → (1,H) first.
        let b_r = self.b_r.val().reshape([1, h]);
        let b_z = self.b_z.val().reshape([1, h]);
        let b_h = self.b_h.val().reshape([1, h]);
        let b_q = self.b_q.val().reshape([1, v]);

        let mut h = state;
        let mut outs = Vec::with_capacity(steps);
        for t in 0..steps {
            let x_t = xs.clone().narrow(1, t, 1).reshape([batch, v]);
            let r = sigmoid(
                x_t.clone().matmul(self.w_xr.val())
                    + h.clone().matmul(self.w_hr.val())
                    + b_r.clone(),
            );
            let z = sigmoid(
                x_t.clone().matmul(self.w_xz.val())
                    + h.clone().matmul(self.w_hz.val())
                    + b_z.clone(),
            );
            let h_tilde = (x_t.matmul(self.w_xh.val())
                + (r * h.clone()).matmul(self.w_hh.val())
                + b_h.clone())
            .tanh();
            h = z.clone() * h + (1.0 - z) * h_tilde; // convex blend old/new
            outs.push(h.clone().matmul(self.w_hq.val()) + b_q.clone());
        }
        let logits: Tensor<B, 2> = Tensor::<B, 2>::stack::<3>(outs, 1).reshape([batch * steps, v]);
        (logits, h)
    }

    fn detach_state(state: &Self::State) -> Self::State {
        state.clone().detach()
    }
}

/// Python (d2l):
///   gru_layer = nn.GRU(vocab_size, num_hiddens)     # 256
///   model = d2l.RNNModel(gru_layer, len(vocab))
///
/// Same drop-in replacement as ch101's LstmLm — but see the module header:
/// Burn's `Gru::forward` returns ONLY the output sequence, so the carried
/// state is recovered as its last timestep.
#[derive(Module, Debug)]
struct GruLm<B: Backend> {
    vocab_size: usize,
    num_hiddens: usize,
    gru: Gru<B>,
    head: Linear<B>,
}

impl<B: Backend> GruLm<B> {
    fn init(vocab_size: usize, device: &Device<B>) -> Self {
        Self {
            vocab_size,
            num_hiddens: NUM_HIDDENS_CONCISE,
            gru: GruConfig::new(vocab_size, NUM_HIDDENS_CONCISE, true).init(device),
            head: LinearConfig::new(NUM_HIDDENS_CONCISE, vocab_size).init(device),
        }
    }
}

impl<B: Backend> CharLm<B> for GruLm<B> {
    /// (batch, hidden) — recovered from the output's last timestep, see below.
    type State = Tensor<B, 2>;

    fn begin_state(&self, batch_size: usize, device: &Device<B>) -> Self::State {
        Tensor::zeros([batch_size, self.num_hiddens], device)
    }

    fn forward_lm(&self, x: Tensor<B, 2, Int>, state: Self::State) -> (Tensor<B, 2>, Self::State) {
        let [batch, steps] = x.dims();
        let xs = x.one_hot(self.vocab_size).float(); // (B,T,V)
        let out = self.gru.forward(xs, Some(state)); // (B,T,H) — NO state returned!
        // The output IS the per-step hidden sequence; the next state is the
        // last timestep: (B,T,H) → (B,1,H) → (B,H).
        let next_state = out
            .clone()
            .narrow(1, steps - 1, 1)
            .reshape([batch, self.num_hiddens]);
        let logits = self
            .head
            .forward(out.reshape([batch * steps, self.num_hiddens]));
        (logits, next_state)
    }

    fn detach_state(state: &Self::State) -> Self::State {
        state.clone().detach()
    }
}

pub fn run() {
    let (corpus, vocab) = data::load_time_machine(&data::time_machine_path())
        .expect("data file missing — see the instructions in d2l-common/src/text.rs");
    let device = Device::<AdB>::default();

    println!("=== §10.2 GRU on Time Machine (scratch, then concise) ===");
    println!(
        "corpus {} chars, vocab {}, BPTT window {NUM_STEPS}",
        corpus.len(),
        vocab.len()
    );

    println!("\n--- GruScratch: 9 raw Params, hand-written reset/update gates ---");
    println!(
        "hidden {NUM_HIDDENS_SCRATCH}, SGD lr={LR_SCRATCH} + grad clipping(1.0), batch {BATCH_SIZE}, {NUM_EPOCHS} epochs"
    );
    let model = GruScratch::<AdB>::init(vocab.len(), &device);
    let trainer = LmTrainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_num_steps(NUM_STEPS)
        .with_lr(LR_SCRATCH);
    trainer.fit(model, &corpus, &vocab, &device);

    println!("\n--- GruLm: burn::nn::Gru + Linear head ---");
    println!(
        "hidden {NUM_HIDDENS_CONCISE}, SGD lr={LR_CONCISE} + grad clipping(1.0), batch {BATCH_SIZE}, {NUM_EPOCHS} epochs"
    );
    let model = GruLm::<AdB>::init(vocab.len(), &device);
    let trainer = LmTrainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_num_steps(NUM_STEPS)
        .with_lr(LR_CONCISE);
    trainer.fit(model, &corpus, &vocab, &device);

    println!("\nCompare with ch101: the GRU drops the LSTM's separate cell state");
    println!("and one gate — fewer parameters, similar perplexity. Its update");
    println!("gate plays the LSTM cell's additive-update role via Z⊙H + (1−Z)⊙H̃.");
}

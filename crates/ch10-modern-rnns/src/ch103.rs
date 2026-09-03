//! §10.3 Deep Recurrent Neural Networks
//! https://d2l.ai/chapter_recurrent-modern/deep-rnn.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! "Deep" for an RNN means STACKED: the per-timestep hidden sequence of
//! layer 1 is the INPUT sequence of layer 2. Each layer keeps its own state
//! (for LSTM: its own (cell, hidden) pair):
//!
//!   H_t^(1) = LSTM_1(X_t,        H_{t−1}^(1))     layer 1: input  (B,T,V)
//!   H_t^(2) = LSTM_2(H_t^(1),    H_{t−1}^(2))     layer 2: input  (B,T,H)
//!   O_t     = H_t^(2)·W_hq + b_q                  logits    (B,T,V)
//!
//! Concise only — stacking two `burn::nn::Lstm` modules by hand; the state
//! becomes a TUPLE of per-layer states, which is the only real new idea over
//! ch101's LstmLm. (A from-scratch deep LSTM would just be ch101's code with
//! the time loop nested twice — no new construct.)
//!
//! ⚠ BURN DIFFERENCE: PyTorch's `nn.LSTM(num_layers=2)` stacks internally
//! and returns one stacked state; Burn's `Lstm` is strictly single-layer
//! (stateless!), so the stack — and the per-layer state plumbing — is
//! explicit here. `detach_state` detaches all four tensors.
//!
//! Run with: cargo run -p d2l-cli -- ch103

use crate::AdB;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig, Lstm, LstmConfig, LstmState};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Int, Tensor};
use d2l_common::lm::{CharLm, LmTrainer};
use d2l_common::text as data;

// Hyperparameters — the book's §10.3 values.
const NUM_LAYERS: usize = 2;
const NUM_EPOCHS: usize = 500;
const BATCH_SIZE: usize = 32;
const NUM_STEPS: usize = 32;
const LR: f64 = 2.0;
const NUM_HIDDENS: usize = 256;

/// Python (d2l):
///   lstm_layer = nn.LSTM(vocab_size, num_hiddens, num_layers)  # 2 layers
///   model = d2l.RNNModel(lstm_layer, len(vocab))
///
/// Burn has no num_layers knob — the stack is written out:
#[derive(Module, Debug)]
struct StackedLstm<B: Backend> {
    vocab_size: usize,
    num_hiddens: usize,
    layer1: Lstm<B>, // input: one-hot chars (B,T,V)
    layer2: Lstm<B>, // input: layer 1's hidden sequence (B,T,H)
    head: Linear<B>,
}

impl<B: Backend> StackedLstm<B> {
    fn init(vocab_size: usize, device: &Device<B>) -> Self {
        Self {
            vocab_size,
            num_hiddens: NUM_HIDDENS,
            layer1: LstmConfig::new(vocab_size, NUM_HIDDENS, true).init(device),
            layer2: LstmConfig::new(NUM_HIDDENS, NUM_HIDDENS, true).init(device),
            head: LinearConfig::new(NUM_HIDDENS, vocab_size).init(device),
        }
    }
}

impl<B: Backend> CharLm<B> for StackedLstm<B> {
    /// One (cell, hidden) LstmState per layer.
    type State = (LstmState<B, 2>, LstmState<B, 2>);

    fn begin_state(&self, batch_size: usize, device: &Device<B>) -> Self::State {
        let zeros = || Tensor::zeros([batch_size, self.num_hiddens], device);
        (
            LstmState::new(zeros(), zeros()),
            LstmState::new(zeros(), zeros()),
        )
    }

    fn forward_lm(&self, x: Tensor<B, 2, Int>, state: Self::State) -> (Tensor<B, 2>, Self::State) {
        let [batch, steps] = x.dims();
        let xs = x.one_hot(self.vocab_size).float(); // (B,T,V)
        // The stack: layer 2 consumes layer 1's OUTPUT SEQUENCE, not its state.
        let (out1, state1) = self.layer1.forward(xs, Some(state.0)); // (B,T,H)
        let (out2, state2) = self.layer2.forward(out1, Some(state.1)); // (B,T,H)
        let logits = self
            .head
            .forward(out2.reshape([batch * steps, self.num_hiddens]));
        (logits, (state1, state2))
    }

    /// Truncated BPTT across the batch boundary: detach all four tensors.
    fn detach_state(state: &Self::State) -> Self::State {
        let det = |s: &LstmState<B, 2>| {
            LstmState::new(s.cell.clone().detach(), s.hidden.clone().detach())
        };
        (det(&state.0), det(&state.1))
    }
}

pub fn run() {
    let (corpus, vocab) = data::load_time_machine(&data::time_machine_path())
        .expect("data file missing — see the instructions in d2l-common/src/text.rs");
    let device = Device::<AdB>::default();

    println!("=== §10.3 Deep RNN: {NUM_LAYERS}-layer stacked LSTM on Time Machine ===");
    println!(
        "corpus {} chars, vocab {}, hidden {NUM_HIDDENS}, BPTT window {NUM_STEPS}",
        corpus.len(),
        vocab.len()
    );
    println!("SGD lr={LR} + grad clipping(1.0), batch {BATCH_SIZE}, {NUM_EPOCHS} epochs\n");

    let model = StackedLstm::<AdB>::init(vocab.len(), &device);
    let trainer = LmTrainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_num_steps(NUM_STEPS)
        .with_lr(LR);
    trainer.fit(model, &corpus, &vocab, &device);

    println!("\nDepth in an RNN is across LAYERS, not time steps: layer 2 sees");
    println!("layer 1's whole hidden sequence at once. Compare perplexity with");
    println!("ch101's single-layer concise LSTM — the deep model needs the same");
    println!("loop, just one more Lstm and a tuple state.");
}

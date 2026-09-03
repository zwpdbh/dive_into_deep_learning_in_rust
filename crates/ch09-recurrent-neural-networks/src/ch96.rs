//! §9.6 Concise Implementation of Recurrent Neural Networks
//! https://d2l.ai/chapter_recurrent-neural-networks/rnn-concise.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! ch95's hand-written recurrence replaced by Burn's `nn::Rnn`. Compare the
//! two files side by side — the `CharLm` contract is identical; only the
//! step function is now library code:
//!
//!   ch95: 5 Param tensors + explicit time loop + tanh      (~40 lines)
//!   ch96: RnnConfig::new(vocab, hidden) + Linear head      (~5 lines)
//!
//! ⚠ BURN DIFFERENCE: Burn's RNN modules are STATELESS — `forward` takes
//! `Option<RnnState>` and returns the new state (PyTorch hides state inside
//! the layer). State carry-over + detach stay explicit in the shared
//! `d2l_common::lm` loop, which is why both files train identically.
//!
//! Run with: cargo run -p d2l-cli -- ch96

use crate::AdB;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::nn::{Rnn, RnnConfig, RnnState};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Int, Tensor};
use d2l_common::lm::{CharLm, LmTrainer};
use d2l_common::text as data;

// Hyperparameters — the book's §9.6 values (note: hidden 256, not 512).
const NUM_EPOCHS: usize = 500;
const BATCH_SIZE: usize = 32;
const NUM_STEPS: usize = 32;
const LR: f64 = 1.0;
const NUM_HIDDENS: usize = 256;

/// Python (d2l):
///   class RNNModel(nn.Module):
///       def __init__(self, rnn_layer, vocab_size):
///           self.rnn = rnn_layer            # nn.RNN(vocab_size, 256)
///           self.linear = nn.LazyLinear(vocab_size)
///       def forward(self, inputs, state):
///           X = F.one_hot(inputs.T, self.vocab_size).type(torch.float32)
///           Y, state = self.rnn(X, state)
///           return self.linear(Y.reshape((-1, Y.shape[-1]))), state
#[derive(Module, Debug)]
struct RnnLm<B: Backend> {
    vocab_size: usize,
    num_hiddens: usize,
    rnn: Rnn<B>,
    head: Linear<B>,
}

impl<B: Backend> RnnLm<B> {
    fn init(vocab_size: usize, device: &Device<B>) -> Self {
        Self {
            vocab_size,
            num_hiddens: NUM_HIDDENS,
            rnn: RnnConfig::new(vocab_size, NUM_HIDDENS, true).init(device),
            head: LinearConfig::new(NUM_HIDDENS, vocab_size).init(device),
        }
    }
}

impl<B: Backend> CharLm<B> for RnnLm<B> {
    type State = RnnState<B, 2>;

    fn begin_state(&self, batch_size: usize, device: &Device<B>) -> Self::State {
        RnnState::new(Tensor::zeros([batch_size, self.num_hiddens], device))
    }

    fn forward_lm(&self, x: Tensor<B, 2, Int>, state: Self::State) -> (Tensor<B, 2>, Self::State) {
        let [batch, steps] = x.dims();
        let xs = x.one_hot(self.vocab_size).float(); // (B,T,V), like ch95
        let (out, state) = self.rnn.forward(xs, Some(state)); // (B,T,H)
        let logits = self
            .head
            .forward(out.reshape([batch * steps, self.num_hiddens]));
        (logits, state)
    }

    fn detach_state(state: &Self::State) -> Self::State {
        RnnState::new(state.hidden.clone().detach())
    }
}

pub fn run() {
    let (corpus, vocab) = data::load_time_machine(&data::time_machine_path())
        .expect("data file missing — see the instructions in d2l-common/src/text.rs");
    let device = Device::<AdB>::default();

    println!("=== §9.6 Concise RNN (burn::nn::Rnn) on Time Machine ===");
    println!(
        "corpus {} chars, vocab {}, hidden {NUM_HIDDENS}, BPTT window {NUM_STEPS}",
        corpus.len(),
        vocab.len()
    );
    println!("SGD lr={LR} + grad clipping(1.0), batch {BATCH_SIZE}, {NUM_EPOCHS} epochs\n");

    let model = RnnLm::<AdB>::init(vocab.len(), &device);
    let trainer = LmTrainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_num_steps(NUM_STEPS)
        .with_lr(LR);
    trainer.fit(model, &corpus, &vocab, &device);

    println!("\nSame training loop, same data as ch95 — only the model body differs.");
    println!("Perplexity should land in the same ballpark as the scratch version.");
}

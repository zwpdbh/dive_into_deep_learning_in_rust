//! §9.5's training machinery for character-level language models — the RNN
//! counterpart of `trainer.rs` (which serves image classification).
//!
//! Shared by every LM section in chapters 9 and 10: the scratch RNN (ch95),
//! the concise RNN (ch96), and the LSTM/GRU/deep/bidirectional models of
//! chapter 10 all differ ONLY in what a "state" is and how one step computes
//! — which is exactly what the [`CharLm`] trait parameterizes.
//!
//! Python (d2l) pieces ported here:
//!   * `seq_data_iter_sequential` — sequential partitioning: the corpus is
//!     cut into `batch_size` contiguous streams; batches slide a (batch,
//!     num_steps) window along them; Y is X shifted by one token
//!   * `train_epoch_ch8` — carry the hidden state ACROSS batches (so the
//!     model sees long-range context), but DETACH it each step: gradients
//!     only flow within one num_steps window (truncated BPTT, §9.7)
//!   * `grad_clipping(net, 1)` — Burn: `SgdConfig::with_grad_clipping`
//!   * `predict_ch9` — warm the state on a prefix, then sample greedily
//!   * perplexity = exp(mean CE) as the metric
//!
//! Unlike Fashion-MNIST, the corpus is tiny (~170 KB), so batches are built
//! straight on the compute device — no host-upload pattern needed.
//!
//! ⚠ BURN DIFFERENCE: Burn's RNN modules are STATELESS — `forward` takes an
//! `Option<State>` and returns the new state (PyTorch hides state inside the
//! module). State carry-over and detaching are therefore explicit and live
//! in the loop below — which is pedagogically better anyway.

use burn::module::{AutodiffModule, Module};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::grad_clipping::GradientClippingConfig;
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Device, ElementConversion, Int, Tensor};
use rand::Rng;

use crate::text::Vocab;

/// A character-level language model: token ids (batch, time) → logits over
/// the vocabulary (batch·time, vocab), carrying an opaque recurrent state.
/// The scratch models implement this with raw `Param` tensors; the concise
/// ones wrap Burn's `Rnn`/`Lstm`/`Gru` modules.
pub trait CharLm<B: Backend>: Module<B> {
    /// The recurrent state: one hidden tensor for RNN/GRU, (cell, hidden)
    /// for LSTM, a tuple of layer states for stacked models.
    type State;

    /// Zero state for a fresh sequence (the book's `net.begin_state`).
    fn begin_state(&self, batch_size: usize, device: &Device<B>) -> Self::State;

    /// One training/inference step over a (batch, time) window.
    fn forward_lm(&self, x: Tensor<B, 2, Int>, state: Self::State) -> (Tensor<B, 2>, Self::State);

    /// The book's `for s in state: s.detach_()` — cut the gradient graph at
    /// the batch boundary (truncated BPTT) while keeping the VALUES.
    fn detach_state(state: &Self::State) -> Self::State;
}

/// Hyperparameters + fit loop (d2l's `train_ch8`).
pub struct LmTrainer {
    pub max_epochs: usize,
    pub batch_size: usize,
    pub num_steps: usize, // the BPTT window length
    pub lr: f64,
}

impl LmTrainer {
    pub fn new(max_epochs: usize) -> Self {
        Self {
            max_epochs,
            batch_size: 32,
            num_steps: 32,
            lr: 1.0,
        }
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    pub fn with_num_steps(mut self, num_steps: usize) -> Self {
        self.num_steps = num_steps;
        self
    }

    pub fn with_lr(mut self, lr: f64) -> Self {
        self.lr = lr;
        self
    }

    /// Sequential partitioning (the book's `seq_data_iter_sequential`):
    /// corpus → batch_size contiguous streams; slide a num_steps window
    /// along all streams in lockstep; Y = X shifted by one. A small random
    /// offset per epoch shifts the boundaries (the book's `random.randint`).
    fn seq_batches(&self, corpus: &[i32]) -> Vec<(Vec<i32>, Vec<i32>)> {
        let offset = rand::rng().random_range(0..self.num_steps.max(1));
        let num_tokens = ((corpus.len() - offset - 1) / self.batch_size) * self.batch_size;
        let stream_len = num_tokens / self.batch_size;
        let num_batches = stream_len / self.num_steps;
        let mut out = Vec::with_capacity(num_batches);
        for b in 0..num_batches {
            let mut xs = Vec::with_capacity(self.batch_size * self.num_steps);
            let mut ys = Vec::with_capacity(self.batch_size * self.num_steps);
            for s in 0..self.batch_size {
                let base = offset + s * stream_len + b * self.num_steps;
                xs.extend_from_slice(&corpus[base..base + self.num_steps]);
                ys.extend_from_slice(&corpus[base + 1..base + self.num_steps + 1]);
            }
            out.push((xs, ys));
        }
        out
    }

    /// `d2l.train_ch8`: truncated-BPTT training with state carry-over,
    /// gradient clipping at norm 1.0, and perplexity + a sample per epoch.
    pub fn fit<B, M>(&self, mut model: M, corpus: &[i32], vocab: &Vocab, device: &Device<B>) -> M
    where
        B: AutodiffBackend,
        M: CharLm<B> + AutodiffModule<B>,
    {
        let loss_fn = CrossEntropyLossConfig::new().init(device);
        let mut optim = SgdConfig::new()
            // The book's `d2l.grad_clipping(net, 1)` — RNNs explode without it.
            .with_gradient_clipping(Some(GradientClippingConfig::Norm(1.0)))
            .init::<B, M>();

        for epoch in 0..self.max_epochs {
            let mut state: Option<M::State> = None;
            let mut loss_sum = 0.0f64;
            let mut n_tokens = 0usize;
            for (xs, ys) in self.seq_batches(corpus) {
                let bs = self.batch_size;
                let ts = self.num_steps;
                let x = Tensor::<B, 1, Int>::from_ints(xs.as_slice(), device).reshape([bs, ts]);
                let y = Tensor::<B, 1, Int>::from_ints(ys.as_slice(), device).reshape([bs * ts]);

                // Carry the state across batches, but detach: values flow,
                // gradients don't (truncated BPTT).
                let s = match state {
                    None => model.begin_state(bs, device),
                    Some(s) => M::detach_state(&s),
                };
                let (logits, s) = model.forward_lm(x, s);

                let l = loss_fn.forward(logits, y);
                let loss: f64 = l.clone().into_scalar().elem();
                loss_sum += loss * (bs * ts) as f64;
                n_tokens += bs * ts;

                let grads = GradientsParams::from_grads(l.backward(), &model);
                model = optim.step(self.lr, model, grads);
                state = Some(s);
            }
            let ppl = (loss_sum / n_tokens as f64).exp();
            let sample = predict(&model, "time traveller", 50, vocab, device);
            println!("epoch {}, perplexity {ppl:.1}", epoch + 1);
            println!("  sample: {sample}");
        }
        model
    }
}

/// The book's `predict_ch9`: warm the state on the prefix (chars appended to
/// the output but not re-predicted), then generate greedily — argmax, no
/// sampling temperature.
pub fn predict<B, M>(
    model: &M,
    prefix: &str,
    num_preds: usize,
    vocab: &Vocab,
    device: &Device<B>,
) -> String
where
    B: Backend,
    M: CharLm<B>,
{
    let mut state = model.begin_state(1, device);
    let mut outputs: Vec<i32> = Vec::new();
    let mut chars = prefix.chars();
    if let Some(first) = chars.next() {
        outputs.push(vocab.get(&first.to_string()));
    }
    let get_input = |id: i32| Tensor::<B, 2, Int>::from_ints([[id]], device);

    // Warm-up: feed the rest of the prefix; only the state matters here.
    for c in chars {
        let id = vocab.get(&c.to_string());
        let (_, s) = model.forward_lm(get_input(id), state);
        state = s;
        outputs.push(id);
    }
    // Predict num_preds steps, feeding each prediction back as the next input.
    for _ in 0..num_preds {
        let (logits, s) = model.forward_lm(get_input(*outputs.last().unwrap()), state);
        state = s;
        let id: i64 = logits.argmax(1).into_scalar().elem();
        outputs.push(id as i32);
    }
    outputs.iter().map(|&i| vocab.token(i as usize)).collect()
}

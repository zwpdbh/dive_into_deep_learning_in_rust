# 9. Recurrent Neural Networks

Corresponds to [d2l.ai Chapter 9](https://d2l.ai/chapter_recurrent-neural-networks/index.html).
Run the code: `cargo run -p d2l-cli -- ch92` (text pipeline) / `ch95` (RNN from scratch) / `ch96` (concise RNN).

## The mental model shift

Images are consumed whole; sequences are consumed one step at a time, with
the model carrying a **hidden state** H forward:

```
H_t = tanh(X_t·W_xh + H_{t−1}·W_hh + b_h)      ← the recurrence
O_t = H_t·W_hq + b_q                            ← per-step prediction
```

One weight set (W_xh, W_hh, W_hq) is reused at EVERY time step — sequence
length changes nothing about the parameter count (contrast: an MLP over a
window hard-codes the window size).

## §9.2 Text → numbers (`d2l_common::text`)

The universal pipeline, on the char-level Time Machine corpus:

```
raw text → normalize (non-letters→space, lowercase)
         → tokenize (char level: each char is a token)
         → Vocab (index 0 = <unk>, then reserved tokens, then by frequency)
         → corpus: flat stream of token ids (170,580 ids, vocab 28)
```

`one_hot` turns an id tensor (B,T) into (B,T,V) — the scratch RNN's input
encoding. (Burn gotcha: `one_hot` needs its output rank annotated, e.g.
`let x: Tensor<B,3> = ids.one_hot(v);`.)

## §9.3–9.4 Language models & RNN math (theory)

- A language model scores P(x₁..xₜ); training = next-token prediction with
  cross-entropy; the metric is **perplexity** = exp(mean CE). Uniform model
  over vocab V has ppl = V (28 here); better → lower, toward 1.
- Labels are just the inputs shifted by one: X = tokens[t..t+n],
  Y = tokens[t+1..t+n+1].

## §9.5 RNN from scratch (`ch95`) + the shared LM trainer

`RnnScratch` holds five raw `Param` tensors and an explicit time loop — the
same from-scratch pattern as ch52's MLP, just recurrent. All the training
machinery lives in `d2l_common::lm` (shared with ch10's LSTM/GRU):

- **Sequential partitioning**: corpus → `batch_size` contiguous streams;
  slide a (batch, num_steps) window; Y = X shifted by one token.
- **Truncated BPTT (§9.7)**: carry the state ACROSS batches (long-range
  context in the values), but `detach()` it each step (gradients only flow
  within one num_steps window — otherwise the graph grows to the whole
  corpus and training explodes in time and memory).
- **Gradient clipping**: RNNs explode without it. Burn:
  `SgdConfig::new().with_gradient_clipping(Some(GradientClippingConfig::Norm(1.0)))`.
  This is why lr=1.0 is safe.
- **Sampling** (`predict`): warm the state on a prefix, then feed each
  greedy argmax prediction back as the next input.

The trait that makes one loop serve every model:

```rust
trait CharLm<B: Backend>: Module<B> {
    type State;                       // Tensor<B,2> for RNN, (cell,hidden) for LSTM, ...
    fn begin_state(&self, batch_size, device) -> State;
    fn forward_lm(&self, x: Tensor<B,2,Int>, state: State) -> (logits, State);
    fn detach_state(state: &State) -> State;
}
```

⚠ **Burn difference**: Burn's `nn::Rnn`/`Lstm`/`Gru` are STATELESS —
`forward(x, Option<State>) -> (output, State)`. PyTorch hides state inside
the layer; here carry-over and detaching are explicit in the training loop.

## §9.6 Concise RNN (`ch96`)

`RnnConfig::new(vocab_size, 256, true)` + `Linear(256 → vocab)` head — ch95's
whole body in ~5 lines, same `CharLm` contract, same trainer, same
perplexity trajectory. Book hyperparams: hidden 256 (ch95 used 512), lr 1,
500 epochs.

## Skipped in code

- §9.1 (autoregressive sine demo): the "predict next from a window of past"
  framing is already ch3's MLP machinery — nothing new to write.
- §9.7 BPTT is theory; its practical consequence IS the detach in §9.5's
  loop, which the code demonstrates directly.

## What to carry forward to ch10

RNNs struggle with long-range dependencies (gradients through many tanh
steps vanish). LSTM (ch101) and GRU (ch102) are the same skeleton with
GATES — learned per-step decisions of what to forget/remember — replacing
the single tanh recurrence. Everything else (data, trainer, sampling) is
unchanged, which is exactly what the `CharLm` trait encodes.

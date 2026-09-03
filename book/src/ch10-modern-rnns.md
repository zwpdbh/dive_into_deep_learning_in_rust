# 10. Modern Recurrent Neural Networks

Corresponds to [d2l.ai Chapter 10](https://d2l.ai/chapter_recurrent-modern/index.html).
Run the code: `cargo run -p d2l-cli -- ch101` (LSTM) / `ch102` (GRU) / `ch103` (deep) / `ch104` (BiRNN) / `ch105` (MT data) / `ch107` (seq2seq) / `ch108` (beam search).

Everything except §10.5–10.8 trains char-level LMs on Time Machine via the
shared `d2l_common::lm` trainer — the models differ ONLY in the `CharLm`
state and step function, which is the point of the chapter.

## §10.1 LSTM (`ch101`) — two states, three gates

The vanilla RNN's single tanh state mixes "remember forever" with "output
now" and fails at both over long ranges. The LSTM splits them: hidden H
(output) and cell C (a slow conveyor belt). Gates are sigmoid squashes in
[0,1] — learned per-step multiplicative switches:

$$
I_t, F_t, O_t = \sigma(X_t W_{x\cdot} + H_{t-1} W_{h\cdot} + b_\cdot), \quad
G_t = \tanh(\dots)
$$
$$
C_t = F_t \odot C_{t-1} + I_t \odot G_t \qquad H_t = O_t \odot \tanh(C_t)
$$

The cell update is ADDITIVE (`F⊙C + I⊙G`), not a fresh squashed
transformation — gradients flow through time largely un-squashed, which is
the whole fix for vanishing gradients. `LstmScratch` (14 raw Params) vs
`LstmLm` (`burn::nn::Lstm` + Linear) — same `CharLm`, side by side.

## §10.2 GRU (`ch102`) — the LSTM diet

Two gates instead of three, no separate cell:

- reset gate R: how much of the old hidden to use when proposing a
  candidate: `H̃ = tanh(X·W + (R ⊙ H)·U + b)`
- update gate Z: interpolation `H = Z ⊙ H + (1 − Z) ⊙ H̃` — a convex blend
  between "keep everything" and "replace with candidate"

Fewer parameters, similar performance; usually the default over LSTM today.

⚠ **Burn gotcha**: `Gru::forward` returns ONLY the output tensor — no final
state (unlike `Rnn`/`Lstm`). But the output IS the per-timestep hidden
sequence, so the next state = its last timestep. Used in ch102 and ch107.

## §10.3 Deep RNNs (`ch103`) and §10.4 BiRNNs (`ch104`)

- Deep = stack LSTM modules; layer 2 reads layer 1's output sequence. State
  becomes a tuple of per-layer states (detach ALL of them).
- BiRNN = forward + backward LSTMs, outputs concatenated → (B,T,2H).
  Deliberately trained as a char LM in ch104 to demonstrate the book's
  warning: it peeks at the future, so it's wrong for prediction — BiRNNs are
  ENCODERS (you'll see this in §10.7 and again in transformers).

## §10.5–10.7 The MT mini-project — where the pieces become a system

**§10.5 (`ch105`, data only)**: fra-eng pipeline — preprocess (space before
punctuation, lowercase), word-level vocabs (`min_freq=2`, reserved
`<pad> <bos> <eos>`), truncate/pad to 10, valid_len per row. Result:
167,130 pairs, src vocab 10012, tgt 17829 (matches the book).

**§10.6** is just the abstract encoder–decoder pattern; §10.7 makes it concrete.

**§10.7 (`ch107`, seq2seq)**: the first model in the book that is *two*
networks talking through a fixed-size vector:

```
ENCODER  Embedding + GRU over English → final hidden state = "the sentence"
DECODER  Embedding + GRU, input at each step = tgt embedding ⊕ context
         (context = encoder's final hidden, broadcast to every step)
```

Three details that define seq2seq training:

1. **Teacher forcing** — the decoder is fed the TRUE previous token
   (`[<bos>] + tgt[:, :-1]`), never its own guesses (inference is the
   opposite: greedy feedback).
2. **Masked CE loss** — padding must not contribute. Burn's
   `CrossEntropyLoss` has no per-token `reduction='none'`, so it's
   hand-rolled: `log_softmax` → `gather` target log-probs → `× (tgt != pad)`
   → `sum / Σmask`.
3. **Adam + grad clipping** — `AdamConfig::new().with_grad_clipping(Some(
   GradientClippingConfig::Norm(1.0)))`. (Naming trap: Adam's builder is
   `with_grad_clipping`, SGD's is `with_gradient_clipping`.)

Deviation: 1-layer GRUs (book uses 2) — Burn's `Gru` is single-layer and
stateless; with one layer the encoder's final hidden = last output timestep
= the context vector, so nothing else changes. After training: greedy
translation + BLEU (k=2).

## §10.8 Beam search (`ch108`)

Greedy decoding commits to argmax at every step — a locally-best token can
globally doom the sentence. Beam search keeps the top-k PARTIAL sequences,
expanding all of them each step; scores are cumulative log-probs
(optionally length-normalized). k=1 IS greedy search — the code prints that
special case. Pure algorithm, no tensors.

## Why this chapter matters even if you "only do vision"

The encoder–decoder → the fixed context vector is the bottleneck → ch11
replaces it with ATTENTION over all encoder states → transformers. And
transformers then come back to vision (ViT, DETR). This chapter is the
conceptual bridge; seq2seq's decoder loop is also the template for any
generative output (captions, actions, commands).

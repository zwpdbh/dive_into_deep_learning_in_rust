//! §10.7 Sequence to Sequence Learning — the chapter's mini-project
//! https://d2l.ai/chapter_recurrent-modern/seq2seq.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! §10.6's abstract ENCODER–DECODER pattern, made concrete for translation:
//!
//!   ENCODER: Embedding(src_vocab, 32) → GRU(32, 32) over the English source;
//!            its final hidden state summarizes the whole sentence.
//!   DECODER: Embedding(tgt_vocab, 32) → GRU(32+32, 32) → Linear(32 → tgt_vocab).
//!            At every step the decoder input is the target embedding
//!            CONCATENATED with the context vector (the encoder's final
//!            hidden state, broadcast to every timestep) — the French
//!            sentence is generated conditioned on the English one.
//!
//! Training details that make seq2seq seq2seq:
//!   * TEACHER FORCING — the decoder is fed the TRUE target shifted by one
//!     (dec_input = [<bos>] + tgt[:, :-1]), never its own predictions
//!   * MASKED cross-entropy — padded positions contribute no loss
//!     (the book's MaskedSoftmaxCELoss; Burn's CrossEntropyLoss has no
//!     per-token `reduction='none'`, so it is hand-rolled here with
//!     log_softmax + gather + a (tgt != <pad>) mask)
//!   * Adam(lr=0.005) with gradient clipping at norm 1.0
//!
//! After training: greedy `predict_seq2seq` on a few sentences + the book's
//! BLEU score (k=2).
//!
//! ⚠ DEVIATIONS FROM THE BOOK:
//!   * The book uses 2-layer GRUs (num_layers=2). Burn's `Gru` is strictly
//!     single-layer and — unlike `Lstm` — does not return its final state
//!     (see ch102's header). With ONE layer, the encoder's final hidden
//!     state IS its output's last timestep, which is also the book's context
//!     vector, so the architecture is unchanged apart from depth.
//!   * The book's `load_data_nmt` demo trains on the first 600 sentence
//!     pairs only (NUM_EXAMPLES below) — kept, so an epoch is seconds.
//!   * The book's loss means over time per sentence, then sums over the
//!     batch; here the loss is summed over masked tokens and divided by the
//!     token count directly (equivalent bookkeeping, one line shorter).
//!
//! Run with: cargo run -p d2l-cli -- ch107

use crate::ch105 as nmt;
use crate::{AdB, B};
use burn::module::{AutodiffModule, Module};
use burn::nn::{Embedding, EmbeddingConfig, Gru, GruConfig, Linear, LinearConfig};
use burn::optim::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use burn::tensor::activation::log_softmax;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, ElementConversion, Int, Tensor};
use rand::seq::SliceRandom;
use std::collections::HashMap;

// Hyperparameters — the book's §10.7 values.
const EMBED_SIZE: usize = 32;
const NUM_HIDDENS: usize = 32;
const NUM_STEPS: usize = 10; // fixed sequence length (ch105's truncation)
const BATCH_SIZE: usize = 64;
const NUM_EPOCHS: usize = 300;
const LR: f64 = 0.005;
const NUM_EXAMPLES: usize = 600; // the book's fast-demo subset (see header)

/// Python (d2l):
///   class Seq2SeqEncoder(d2l.Encoder):
///       def __init__(self, vocab_size, embed_size, num_hiddens, num_layers):
///           self.embedding = nn.Embedding(vocab_size, embed_size)
///           self.rnn = nn.GRU(embed_size, num_hiddens, num_layers)
///       def forward(self, X):
///           X = self.embedding(X)
///           output, state = self.rnn(X)
///           return output, state
#[derive(Module, Debug)]
struct Seq2SeqEncoder<B: Backend> {
    embedding: Embedding<B>,
    gru: Gru<B>,
}

impl<B: Backend> Seq2SeqEncoder<B> {
    fn init(vocab_size: usize, device: &Device<B>) -> Self {
        Self {
            embedding: EmbeddingConfig::new(vocab_size, EMBED_SIZE).init(device),
            gru: GruConfig::new(EMBED_SIZE, NUM_HIDDENS, true).init(device),
        }
    }

    /// (B,T) ids → (per-step outputs (B,T,H), final hidden (B,H)).
    /// Burn's Gru returns no final state; with one layer it equals the
    /// output's last timestep (see the module header).
    fn forward(&self, x: Tensor<B, 2, Int>) -> (Tensor<B, 3>, Tensor<B, 2>) {
        let emb = self.embedding.forward(x); // (B,T,E)
        let out = self.gru.forward(emb, None); // (B,T,H), zero init state
        let [batch, steps, hidden] = out.dims();
        let final_hidden = out.clone().narrow(1, steps - 1, 1).reshape([batch, hidden]);
        (out, final_hidden)
    }
}

/// Python (d2l):
///   class Seq2SeqDecoder(d2l.Decoder):
///       def __init__(self, vocab_size, embed_size, num_hiddens, num_layers):
///           self.embedding = nn.Embedding(vocab_size, embed_size)
///           self.rnn = nn.GRU(embed_size + num_hiddens, num_hiddens, num_layers)
///           self.dense = nn.Linear(num_hiddens, vocab_size)
///       def init_state(self, enc_outputs, *args):
///           return enc_outputs[1]          # encoder final hidden
///       def forward(self, X, state):
///           X = self.embedding(X)
///           context = state[-1].repeat(X.shape[0], 1, 1)   # broadcast to every step
///           X_and_context = torch.cat((X, context), 2)
///           output, state = self.rnn(X_and_context, state)
///           return self.dense(output), state
#[derive(Module, Debug)]
struct Seq2SeqDecoder<B: Backend> {
    embedding: Embedding<B>,
    gru: Gru<B>,
    dense: Linear<B>,
}

impl<B: Backend> Seq2SeqDecoder<B> {
    fn init(vocab_size: usize, device: &Device<B>) -> Self {
        Self {
            embedding: EmbeddingConfig::new(vocab_size, EMBED_SIZE).init(device),
            gru: GruConfig::new(EMBED_SIZE + NUM_HIDDENS, NUM_HIDDENS, true).init(device),
            dense: LinearConfig::new(NUM_HIDDENS, vocab_size).init(device),
        }
    }

    /// (B,T) ids + init state (B,H) → (logits (B·T,V), new state (B,H)).
    /// The context (encoder final hidden) is repeated at EVERY timestep and
    /// concatenated to the embeddings — the decoder always sees the source.
    fn forward(&self, x: Tensor<B, 2, Int>, state: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let [batch, steps] = x.dims();
        let emb = self.embedding.forward(x); // (B,T,E)
        let context = state
            .clone()
            .reshape([batch, 1, NUM_HIDDENS])
            .repeat_dim(1, steps); // (B,T,H)
        let x_and_context = Tensor::cat(vec![emb, context], 2); // (B,T,E+H)
        let out = self.gru.forward(x_and_context, Some(state)); // (B,T,H)
        let next_state = out
            .clone()
            .narrow(1, steps - 1, 1)
            .reshape([batch, NUM_HIDDENS]);
        let logits = self
            .dense
            .forward(out.reshape([batch * steps, NUM_HIDDENS]));
        (logits, next_state)
    }
}

/// Python (d2l): `d2l.EncoderDecoder(encoder, decoder)` + `forward(X, dec_input)`.
#[derive(Module, Debug)]
struct Seq2Seq<B: Backend> {
    encoder: Seq2SeqEncoder<B>,
    decoder: Seq2SeqDecoder<B>,
}

impl<B: Backend> Seq2Seq<B> {
    /// Teacher forcing: dec_input carries the true prefix; the logits align
    /// with the full target sequence.
    fn forward(&self, src: Tensor<B, 2, Int>, dec_input: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let (_enc_out, enc_final_hidden) = self.encoder.forward(src);
        let (logits, _state) = self.decoder.forward(dec_input, enc_final_hidden);
        logits
    }
}

/// Python (d2l) — MaskedSoftmaxCELoss, hand-rolled (Burn's CrossEntropyLoss
/// only has Mean/Sum/BatchMean reductions, no per-token `reduction='none'`):
///   weights = sequence_mask(ones_like(label), valid_len)   # 0 at <pad>
///   unweighted = cross_entropy(pred, label, reduction='none')
///   return (unweighted * weights).mean(dim=1)
///
/// Here: per-token CE = −log_softmax(logits)[target] via gather, times the
/// mask, summed and divided by the valid-token count (see header).
fn masked_softmax_ce(
    logits: Tensor<AdB, 2>,       // (B·T, V)
    targets: Tensor<AdB, 2, Int>, // (B·T, 1)
    mask: Tensor<AdB, 1>,         // (B·T,) — 1.0 on real tokens, 0.0 on <pad>
) -> (Tensor<AdB, 1>, f64) {
    let n_tokens = logits.dims()[0];
    let log_probs = log_softmax(logits, 1); // (B·T, V)
    let token_loss = -log_probs.gather(1, targets).reshape([n_tokens]); // (B·T,)
    let n_valid: f64 = mask.clone().sum().into_scalar().elem();
    let loss = (token_loss * mask.clone()).sum() / mask.sum();
    (loss, n_valid)
}

/// Python (d2l): `train_seq2seq` — shuffled minibatches, teacher forcing,
/// masked loss, Adam + grad clipping.
fn train_seq2seq(data: &nmt::NmtData, device: &Device<AdB>) -> Seq2Seq<AdB> {
    let bos = data.tgt_vocab.get("<bos>");
    let pad = data.tgt_vocab.get("<pad>");
    let n = data.src.len();
    let mut model = Seq2Seq {
        encoder: Seq2SeqEncoder::init(data.src_vocab.len(), device),
        decoder: Seq2SeqDecoder::init(data.tgt_vocab.len(), device),
    };
    // NOTE: Adam's builder is `with_grad_clipping` (SGD's is
    // `with_gradient_clipping`) — easy to mix up.
    let mut optim = AdamConfig::new()
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init::<AdB, Seq2Seq<AdB>>();

    for epoch in 0..NUM_EPOCHS {
        let mut indices: Vec<usize> = (0..n).collect();
        indices.shuffle(&mut rand::rng());
        let (mut loss_sum, mut token_sum) = (0.0f64, 0.0f64);
        for chunk in indices.chunks(BATCH_SIZE) {
            let bs = chunk.len();
            // Build the batch on the host: src ids, teacher-forced decoder
            // input ([<bos>] + tgt[:-1]), decoder target (tgt), pad mask.
            let mut src_flat = Vec::with_capacity(bs * NUM_STEPS);
            let mut dec_in_flat = Vec::with_capacity(bs * NUM_STEPS);
            let mut tgt_flat = Vec::with_capacity(bs * NUM_STEPS);
            let mut mask_flat = Vec::with_capacity(bs * NUM_STEPS);
            for &i in chunk {
                src_flat.extend_from_slice(&data.src[i]);
                dec_in_flat.push(bos);
                dec_in_flat.extend_from_slice(&data.tgt[i][..NUM_STEPS - 1]);
                tgt_flat.extend_from_slice(&data.tgt[i]);
                mask_flat.extend(data.tgt[i].iter().map(|&t| (t != pad) as i32 as f32));
            }
            let src = Tensor::<AdB, 1, Int>::from_ints(src_flat.as_slice(), device)
                .reshape([bs, NUM_STEPS]);
            let dec_in = Tensor::<AdB, 1, Int>::from_ints(dec_in_flat.as_slice(), device)
                .reshape([bs, NUM_STEPS]);
            let tgt = Tensor::<AdB, 1, Int>::from_ints(tgt_flat.as_slice(), device)
                .reshape([bs * NUM_STEPS, 1]);
            let mask = Tensor::<AdB, 1>::from_floats(mask_flat.as_slice(), device);

            let logits = model.forward(src, dec_in);
            let (loss, n_valid) = masked_softmax_ce(logits, tgt, mask);
            let l: f64 = loss.clone().into_scalar().elem();
            loss_sum += l * n_valid;
            token_sum += n_valid;

            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(LR, model, grads);
        }
        if (epoch + 1) % 50 == 0 || epoch == 0 {
            println!("epoch {}, loss {:.4}", epoch + 1, loss_sum / token_sum);
        }
    }
    model
}

/// Python (d2l): `predict_seq2seq` — encode once, decode greedily until
/// <eos> (argmax, no sampling — ch108's beam search is the upgrade).
fn predict_seq2seq(
    model: &Seq2Seq<B>,
    src_sentence: &str,
    data: &nmt::NmtData,
    device: &Device<B>,
) -> String {
    // Tokenize the input the same way the dataset was (ch105's pipeline).
    let text = nmt::preprocess_nmt(src_sentence);
    let mut src_ids: Vec<i32> = text
        .split_whitespace()
        .map(|t| data.src_vocab.get(t))
        .collect();
    src_ids.push(data.src_vocab.get("<eos>"));
    let src_ids = nmt::truncate_pad(&src_ids, NUM_STEPS, data.src_vocab.get("<pad>"));
    let enc_x = Tensor::<B, 1, Int>::from_ints(src_ids.as_slice(), device).reshape([1, NUM_STEPS]);

    let (_enc_out, enc_final_hidden) = model.encoder.forward(enc_x);
    let mut dec_state = enc_final_hidden; // decoder init state = context
    let bos = data.tgt_vocab.get("<bos>");
    let eos = data.tgt_vocab.get("<eos>");
    let mut output: Vec<i32> = Vec::new();
    for _ in 0..NUM_STEPS {
        let prev = *output.last().unwrap_or(&bos);
        let dec_x = Tensor::<B, 2, Int>::from_ints([[prev]], device);
        let (logits, state) = model.decoder.forward(dec_x, dec_state);
        dec_state = state;
        let pred: i64 = logits.argmax(1).into_scalar().elem();
        let pred = pred as i32;
        if pred == eos {
            break;
        }
        output.push(pred);
    }
    output
        .iter()
        .map(|&i| data.tgt_vocab.token(i as usize))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Python (d2l): `bleu(pred_seq, label_seq, k)` — brevity penalty times
/// geometric-mean n-gram precision, n = 1..=k.
fn bleu(pred_seq: &str, label_seq: &str, k: usize) -> f64 {
    let pred_tokens: Vec<&str> = pred_seq.split(' ').collect();
    let label_tokens: Vec<&str> = label_seq.split(' ').collect();
    let (len_pred, len_label) = (pred_tokens.len() as f64, label_tokens.len() as f64);
    let mut score = (1.0 - len_label / len_pred).min(0.0).exp(); // brevity penalty
    for n in 1..=k {
        let mut num_matches = 0;
        let mut label_subs: HashMap<String, i32> = HashMap::new();
        for i in 0..label_tokens.len() - n + 1 {
            *label_subs
                .entry(label_tokens[i..i + n].join(" "))
                .or_insert(0) += 1;
        }
        for i in 0..pred_tokens.len() - n + 1 {
            let key = pred_tokens[i..i + n].join(" ");
            if let Some(count) = label_subs.get_mut(&key)
                && *count > 0
            {
                num_matches += 1;
                *count -= 1;
            }
        }
        score *= (num_matches as f64 / (len_pred - n as f64 + 1.0)).powf(0.5f64.powi(n as i32));
    }
    score
}

pub fn run() {
    let data = nmt::load_data_nmt(NUM_STEPS, Some(NUM_EXAMPLES))
        .expect("fra-eng data missing — see crates/ch10-modern-rnns/src/ch105.rs");
    let device = Device::<AdB>::default();

    println!("=== §10.7 Seq2Seq: GRU encoder–decoder for eng→fra translation ===");
    println!(
        "{} pairs, src vocab {}, tgt vocab {}, embed {EMBED_SIZE}, hidden {NUM_HIDDENS}, num_steps {NUM_STEPS}",
        data.src.len(),
        data.src_vocab.len(),
        data.tgt_vocab.len()
    );
    println!("Adam lr={LR} + grad clipping(1.0), batch {BATCH_SIZE}, {NUM_EPOCHS} epochs");
    println!("(1-layer GRUs — the book uses 2; see the header for why)\n");

    let model = train_seq2seq(&data, &device);

    // Greedy decoding runs on the inference backend (no gradient graph).
    let model = model.valid();
    let infer_device = Device::<B>::default();

    println!("\n--- greedy predict_seq2seq + BLEU (k=2) ---");
    // The book's four sentences ...
    let engs = ["go .", "i lost .", "he's calm .", "i'm home ."];
    let fras = [
        "va !",
        "j'ai perdu .",
        "il est calme .",
        "je suis chez moi .",
    ];
    for (eng, fra) in engs.iter().zip(fras) {
        let pred = predict_seq2seq(&model, eng, &data, &infer_device);
        println!(
            "{eng:>14} → {pred}  (ref: {fra}, bleu {:.3})",
            bleu(&pred, fra, 2)
        );
    }
    // ... plus a few more from the dataset.
    let engs = ["i'm lost .", "cheers !", "run !"];
    let fras = ["je suis perdu .", "santé !", "cours !"];
    for (eng, fra) in engs.iter().zip(fras) {
        let pred = predict_seq2seq(&model, eng, &data, &infer_device);
        println!(
            "{eng:>14} → {pred}  (ref: {fra}, bleu {:.3})",
            bleu(&pred, fra, 2)
        );
    }

    println!("\nTrained on only {NUM_EXAMPLES} pairs, the model memorizes short");
    println!("frequent patterns — the book's point is the ARCHITECTURE (encode");
    println!("→ context vector → decode), not production-quality translation.");
    println!("Greedy decoding here; ch108 shows the alternative (beam search).");
}

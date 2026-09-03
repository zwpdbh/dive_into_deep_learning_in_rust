//! d2l-cli — runs the d2l.ai examples reimplemented in Rust with Burn.
//!
//! Chapter crates are libraries; each section is exposed as `exNN::run()`
//! (e.g. §3.3 → `ex33`). Add a subcommand here when you add a section.
//!
//! Usage:
//!   cargo run -p d2l-cli -- --help
//!   cargo run -p d2l-cli -- ex33

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "d2l", about = "d2l.ai examples in Rust (Burn)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Chapter 2: Preliminaries (all sections)
    Ch02,
    /// §3.3 Synthetic regression data: generate y = Xw + b + noise, minibatch iteration
    Ch33,
    /// §3.4 Linear regression from scratch: manual model, loss, SGD, training loop
    Ch34,
    /// §3.5 Concise linear regression: nn::Linear layer, MSELoss, optim::Sgd
    Ch35,
    /// §3.7 Weight decay: L2 regularization from scratch and via SgdConfig
    Ch37,
    /// §4.2 Fashion-MNIST: IDX parsing, inspection, minibatch timing
    Ch42,
    /// §4.4 Softmax regression from scratch: manual softmax, cross-entropy, SGD
    Ch44,
    /// §4.5 Concise softmax regression: nn::Linear + CrossEntropyLoss
    Ch45,
    /// §5.2 MLP: hidden layer + ReLU, from scratch and concise
    Ch52,
    /// §5.4 Numerical stability: exploding values, vanishing gradients, Xavier init
    Ch54,
    /// §5.6 Dropout: dropout_layer from scratch and nn::Dropout concise
    Ch56,
    /// §5.7 Kaggle house prices: preprocessing, k-fold CV, submission.csv
    Ch57,
    /// §7.2 Convolutions from scratch: corr2d, edge detection, learn a kernel; §7.3–7.5 demos
    Ch72,
    /// §7.6 LeNet on Fashion-MNIST (trained with the shared Trainer)
    Ch76,
    /// §8.2 VGG: network-in-blocks — VggBlock (n× conv 3×3 + ReLU → maxpool), Vec<Module> as Sequential
    Ch82,
    /// §8.3 NiN: 1×1 convs as channel MLPs, global average pooling (input-size-agnostic head)
    Ch83,
    /// §8.4 GoogLeNet: Inception block only — parallel branches + channel concat + 1×1 bottlenecks
    Ch84,
    /// §8.5 BatchNorm: from-scratch batch_norm demo + LeNet+BN at lr=1.0, model.valid() eval
    Ch85,
    /// §8.6 ResNet: residual blocks y=F(x)+x with 1×1 shortcut, mini ResNet + GAP
    Ch86,
    /// §9.2 Text preprocessing: tokenization, Vocab, Time Machine corpus, one_hot demo
    Ch92,
    /// §9.5 RNN from scratch: raw Params, one-hot, explicit time loop, truncated BPTT
    Ch95,
    /// §9.6 Concise RNN: burn::nn::Rnn + Linear head, same CharLm contract
    Ch96,
    /// §10.1 LSTM: four gates + cell state, from scratch and via burn::nn::Lstm
    Ch101,
    /// §10.2 GRU: reset/update gates, from scratch and via burn::nn::Gru
    Ch102,
    /// §10.3 Deep RNN: two stacked burn::nn::Lstm layers, tuple state
    Ch103,
    /// §10.4 Bidirectional LSTM as a char LM — the book's "wrong for LM" warning, demonstrated
    Ch104,
    /// §10.5 Machine translation dataset: fra-eng pipeline, vocabs, truncate/pad (no training)
    Ch105,
    /// §10.7 Seq2seq: GRU encoder–decoder, teacher forcing, masked CE, BLEU
    Ch107,
    /// §10.8 Beam search: classic toy demo, pure math (no tensors)
    Ch108,
}

fn main() {
    match Cli::parse().command {
        Commands::Ch02 => ch02_preliminaries::run(),
        Commands::Ch33 => ch03_linear_nn_regression::ch33::run(),
        Commands::Ch34 => ch03_linear_nn_regression::ch34::run(),
        Commands::Ch35 => ch03_linear_nn_regression::ch35::run(),
        Commands::Ch37 => ch03_linear_nn_regression::ch37::run(),
        Commands::Ch42 => ch04_linear_nn_classification::ch42::run(),
        Commands::Ch44 => ch04_linear_nn_classification::ch44::run(),
        Commands::Ch45 => ch04_linear_nn_classification::ch45::run(),
        Commands::Ch52 => ch05_multilayer_perceptrons::ch52::run(),
        Commands::Ch54 => ch05_multilayer_perceptrons::ch54::run(),
        Commands::Ch56 => ch05_multilayer_perceptrons::ch56::run(),
        Commands::Ch57 => ch05_multilayer_perceptrons::ch57::run(),
        Commands::Ch72 => ch07_convolutional_neural_networks::ch72::run(),
        Commands::Ch76 => ch07_convolutional_neural_networks::ch76::run(),
        Commands::Ch82 => ch08_modern_cnns::ch82::run(),
        Commands::Ch83 => ch08_modern_cnns::ch83::run(),
        Commands::Ch84 => ch08_modern_cnns::ch84::run(),
        Commands::Ch85 => ch08_modern_cnns::ch85::run(),
        Commands::Ch86 => ch08_modern_cnns::ch86::run(),
        Commands::Ch92 => ch09_recurrent_neural_networks::ch92::run(),
        Commands::Ch95 => ch09_recurrent_neural_networks::ch95::run(),
        Commands::Ch96 => ch09_recurrent_neural_networks::ch96::run(),
        Commands::Ch101 => ch10_modern_rnns::ch101::run(),
        Commands::Ch102 => ch10_modern_rnns::ch102::run(),
        Commands::Ch103 => ch10_modern_rnns::ch103::run(),
        Commands::Ch104 => ch10_modern_rnns::ch104::run(),
        Commands::Ch105 => ch10_modern_rnns::ch105::run(),
        Commands::Ch107 => ch10_modern_rnns::ch107::run(),
        Commands::Ch108 => ch10_modern_rnns::ch108::run(),
    }
}

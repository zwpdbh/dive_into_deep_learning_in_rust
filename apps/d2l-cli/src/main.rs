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
}

fn main() {
    match Cli::parse().command {
        Commands::Ch02 => ch02_preliminaries::run(),
        Commands::Ch33 => ch03_linear_nn_regression::ch33::run(),
        Commands::Ch34 => ch03_linear_nn_regression::ch34::run(),
        Commands::Ch35 => ch03_linear_nn_regression::ch35::run(),
    }
}

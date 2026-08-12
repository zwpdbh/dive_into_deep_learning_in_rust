//! Workspace automation tasks (cargo-xtask pattern).
//!
//! Usage:
//!   cargo xtask book        # serve the mdBook notes with live reload (opens browser)
//!   cargo xtask book build  # build the static site into book/book/
//!   cargo xtask jupyter     # launch JupyterLab from the Python venv (d2l book code)

use std::path::Path;
use std::process::{Command, ExitStatus};

fn main() {
    let mut args = std::env::args().skip(1); // skip "xtask"
    match args.next().as_deref() {
        Some("book") => book(args.next().as_deref()),
        Some("jupyter") => jupyter(),
        _ => {
            eprintln!("Usage:");
            eprintln!("  cargo xtask book        serve the mdBook notes (live reload, opens browser)");
            eprintln!("  cargo xtask book build  build the static site into book/book/");
            eprintln!("  cargo xtask jupyter     launch JupyterLab from the Python venv");
            std::process::exit(1);
        }
    }
}

fn book(sub: Option<&str>) {
    let mut cmd = Command::new("mdbook");
    match sub {
        None => {
            cmd.arg("serve").arg("--open");
        }
        Some("build") => {
            cmd.arg("build");
        }
        Some(other) => {
            eprintln!("unknown subcommand: book {other}");
            std::process::exit(1);
        }
    }

    let status: ExitStatus = cmd
        .current_dir("book")
        .status()
        .unwrap_or_else(|e| {
            eprintln!("failed to run mdbook: {e}");
            eprintln!("hint: install it with `cargo install mdbook`");
            std::process::exit(1);
        });

    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
}

/// Launch JupyterLab using the venv's binary directly (no `source activate` needed).
fn jupyter() {
    let bin = Path::new(".venv/bin/jupyter");
    if !bin.exists() {
        eprintln!("JupyterLab not found at {}", bin.display());
        eprintln!("hint: set up the Python env first:");
        eprintln!("  uv venv --python 3.12 .venv");
        eprintln!("  uv pip install torch torchvision jupyterlab matplotlib pandas");
        eprintln!("  uv pip install --no-deps d2l");
        std::process::exit(1);
    }

    let status = Command::new(bin)
        .arg("lab")
        .status()
        .expect("failed to launch jupyter");

    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
}

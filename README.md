# Dive into Deep Learning — in Rust

A learning workspace for working through [d2l.ai (Dive into Deep Learning)](https://d2l.ai/index.html)
in two parallel tracks:

1. **Python track** — follow the book as-is with its official PyTorch code (`d2l` package).
2. **Rust track** — re-implement each chapter in idiomatic Rust using [Burn](https://burn.dev),
   a pure-Rust deep learning framework (no C++/libtorch dependency, GPU via WGPU/Vulkan).

## Python track (following the book)

**Setup** (run once — downloads ~2.8 GB of CUDA-enabled PyTorch wheels):

```bash
cd /home/zw/code/rust_programming/dive_into_deep_learning_in_rust
uv pip install torch torchvision jupyterlab matplotlib pandas
uv pip install --no-deps d2l   # --no-deps: d2l pins outdated deps that would build from source
```

**Daily use:**

```bash
cargo xtask jupyter     # launch JupyterLab (opens browser, no activate needed)
```

or, if you prefer the classic way:

```bash
source .venv/bin/activate
jupyter lab
python -c "import torch; print(torch.cuda.is_available())"  # should print True (RTX 3090)
```

Book chapters: <https://d2l.ai/chapter_introduction/index.html>

## Rust track

A Cargo workspace. Each book chapter is a small binary crate under `crates/`.

```bash
cargo run -p ch02-preliminaries    # Chapter 2: tensors, linear algebra, autodiff
```

| Chapter | Crate | Status |
|---------|-------|--------|
| 2. Preliminaries | `ch02-preliminaries` | ✅ |
| 3. Linear Networks for Regression | `ch03-linear-nn-regression` | ✅ |
| 4. Linear Networks for Classification | `ch04-linear-nn-classification` | ✅ |
| 5. Multilayer Perceptrons | `ch05-multilayer-perceptrons` | ✅ |

Chapter 3+ are library crates run through the CLI app, e.g. `cargo run -p d2l-cli -- ch44`
(`cargo run -p d2l-cli -- --help` lists all sections). Chapter 4 also needs the
Fashion-MNIST files in `data/fashion-mnist/` — see the download commands in
`crates/ch04-linear-nn-classification/src/data.rs`.

## Daily learning loop

```bash
cargo xtask jupyter   # 1. follow the book with its official PyTorch code
cargo run -p ch02-preliminaries   # 2. re-implement the chapter in Rust (Burn)
cargo xtask book      # 3. write/preview your notes as an ebook
```

## Adding the next chapter

```bash
cargo new crates/ch03-linear-networks --name ch03-linear-networks
# add `burn = { workspace = true }` to its Cargo.toml, then:
cargo run -p ch03-linear-networks
```

### Using the GPU in Rust

Chapters run on the GPU by default: each chapter crate's `lib.rs` sets
`pub type B = burn::backend::Wgpu` (Vulkan — no CUDA toolkit needed on the
RTX 3090). Swap it to `burn::backend::NdArray<f32>` for a portable CPU run.
Datasets live on the host and minibatches are uploaded per step — a full
dataset tensor would exceed wgpu's per-buffer size limit.

## Learning notes book (mdBook)

The `book/` directory is an [mdBook](https://rust-lang.github.io/mdBook/) — the same tool that builds
the Rust Book and the Burn Book. Notes are Markdown; code snippets are **included live** from
`crates/` via `{{#include ../../crates/...}}` so they never go stale.

```bash
cargo install mdbook          # one-time install (compiles for ~2 min)
cargo xtask book              # live-reloading preview, opens browser automatically
```

## Layout

```
├── .venv/                  # Python environment (uv, Python 3.12)
├── Cargo.toml              # Rust workspace root (burn pinned here)
├── crates/
│   ├── ch02-preliminaries/         # d2l.ai Chapter 2 in Burn
│   ├── ch03-linear-nn-regression/  # Chapter 3: regression
│   ├── ch04-linear-nn-classification/ # Chapter 4: Fashion-MNIST classification
│   └── d2l-common/                 # utilities shared by 2+ chapters (minibatch dataloader)
├── apps/
│   └── d2l-cli/            # runs each section: cargo run -p d2l-cli -- chNN
├── book/                   # mdBook learning notes (renders to an ebook site)
│   ├── book.toml
│   └── src/                # Markdown chapters, SUMMARY.md is the table of contents
└── README.md
```

# AGENTS.md

## Purpose
Learning workspace for following https://d2l.ai (Dive into Deep Learning) with two tracks:
- **Python track**: official book code (PyTorch + `d2l` package) in `.venv/`
- **Rust track**: re-implementing each chapter with the Burn framework (`crates/chXX-*/`)

## Commands
- Python env: `source .venv/bin/activate` (uv-managed, Python 3.12)
- Install Python deps: `uv pip install torch torchvision jupyterlab matplotlib pandas && uv pip install --no-deps d2l` (d2l **must** use `--no-deps` — it pins pandas 2.0.3 which builds from source on Python 3.12)
- Run an example: `cargo run -p d2l-cli -- <subcommand>` (e.g. `cargo run -p d2l-cli -- ch33` for §3.3; `cargo run -p d2l-cli -- --help` lists all)
- Launch JupyterLab (Python track): `cargo xtask jupyter`
- Preview the notes book: `cargo xtask book` (requires `cargo install mdbook` once); `cargo xtask book build` for the static site
- Add a chapter crate: `cargo new crates/chNN-slug --lib --name chNN-slug` + `burn = { workspace = true }` in its Cargo.toml
- Add a section example: new `chNN.rs` module in the chapter crate exposing `pub fn run()` + a subcommand in `apps/d2l-cli/src/main.rs`
- Add a book chapter: new `.md` in `book/src/` + entry in `book/src/SUMMARY.md`

## Conventions
- The `burn` dependency is pinned once in the workspace root `Cargo.toml` (`[workspace.dependencies]`); chapter crates always use `burn = { workspace = true }`.
- Burn features enabled: `train` (autodiff + training), `ndarray` (CPU backend), `wgpu` (GPU via Vulkan, no CUDA needed), `vision`.
- `crates/` is for **library** crates: one per chapter (`chNN-slug`), plus `d2l-common` for utilities shared by 2+ chapters (currently: the §3.3.2 minibatch `dataloader`, generic over tensor type so it serves both regression and classification; the Fashion-MNIST IDX loader `fashion_mnist`; `trainer` — the d2l `Trainer`/`trainer.fit(model, data)` pattern, one generic SGD loop for any `ImageClassifier` module, with an overridable `loss` so from-scratch models keep hand-written math; `text` — the §9.2 pipeline (`Vocab`, char tokenize, Time Machine loader); and `lm` — the §9.5 char-LM machinery: the `CharLm` trait (opaque recurrent `State`, `begin_state`/`forward_lm`/`detach_state`), sequential partitioning, truncated-BPTT `LmTrainer` loop with `Norm(1.0)` grad clipping, perplexity logging, greedy `predict`).
- `apps/` is for **executable** crates (`d2l-cli` is the runner). Examples run via clap subcommands named `chNN` (§3.3 → `ch33`); each section's entry point is `pub fn run()` in its own `chNN.rs` module, commented with its d2l.ai section number.
- Default backend in examples: GPU `Wgpu` (Vulkan, works on the RTX 3090 without CUDA). The switch lives in each chapter crate's `lib.rs` (`pub type B` / `pub type AdB`); swap to `burn::backend::NdArray<f32>` for a portable CPU run. Note the Int element type differs (i32 on Wgpu, i64 on NdArray) — write backend-agnostic code (`i64::from(scalar)`, `arange` takes `Range<i64>`).
- Keep chapter crates minimal; when a utility is needed by a 2nd chapter, move it into `d2l-common` and re-export it from the chapter crate (`pub use d2l_common::...`) so existing `crate::...` paths keep working.

## Gotchas
- First `cargo build` of Burn is slow (wgpu is large); later builds are incremental.
- wgpu refuses per-buffer allocations above its limit (~128–256 MB): the full Fashion-MNIST train set (188 MB) CANNOT live on the GPU as one tensor. Datasets stay on the host (`d2l-common::fashion_mnist` loads onto `NdArray`); minibatches are uploaded per step via `d2l-common::dataloader::to_backend` / `to_backend_int`.
- With the Wgpu backend, `optim.step` over a `Module` needs `#![recursion_limit = "256"]` at the top of the chapter crate's lib.rs (huge wgpu-core types overflow rustc's default trait-solver limit).
- The workspace uses burn 0.21, where `Backend::Device` moved to the supertrait `BackendTypes` — use the `burn::tensor::Device<B>` alias instead of `<B as Backend>::Device`.
- ch57 (Kaggle house prices) declares its own local CPU backend (`Autodiff<NdArray<f32>>` in `ch57.rs`), NOT the chapter's `lib.rs` Wgpu switch: the dataset is tiny (~2 MB), and the on-GPU narrow/cat/select chain produced nondeterministic readback garbage on Wgpu (burn 0.21).
- Text datasets (Time Machine, fra-eng for ch9–10) live in `data/` (gitignored); download instructions are in `d2l-common/src/text.rs` and `ch10-modern-rnns/src/ch105.rs`. Text corpora are tiny (~170 KB) — LM batches are built directly on the GPU device; the Fashion-MNIST host-upload pattern does NOT apply.
- Burn's `nn::Rnn`/`Lstm`/`Gru` are STATELESS: `forward(x, Option<State>) -> (output, State)`; state carry-over and `detach()` (truncated BPTT) are the caller's job (see `d2l-common/src/lm.rs`). Exception: `Gru::forward` returns ONLY the output — the next state is its last timestep. `BiLstm` uses rank-3 `[2, batch, hidden]` states.
- `BatchNorm` and `Dropout` pick train-vs-inference from `B::ad_enabled(device)`, not a module flag — on the `Autodiff` backend they always behave as training. For a real eval, convert with `model.valid()` (inner autodiff-off backend) first (see `ch08-modern-cnns/src/ch85.rs`).
- Burn broadcasts only across EQUAL ranks: reshape 1-D biases to `[1, n]` before adding to `(B, n)` matmul results. `Tensor::one_hot` and `Tensor::stack` need their output-rank const generics annotated (`let x: Tensor<B,3> = ids.one_hot(v);`, `Tensor::<B,2>::stack::<3>(v, 1)`).
- Optimizer grad-clipping builders are inconsistently named in burn 0.21: `SgdConfig::with_gradient_clipping(...)` vs `AdamConfig::with_grad_clipping(...)`; both take `Some(GradientClippingConfig::Norm(1.0))` (from `burn::optim::grad_clipping`).
- ch10 additionally depends on `rand = "0.9"` (ch107's batch shuffling).
- Do not commit `.venv/`, `target/`, or downloaded datasets (see `.gitignore`).

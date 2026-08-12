# AGENTS.md

## Purpose
Learning workspace for following https://d2l.ai (Dive into Deep Learning) with two tracks:
- **Python track**: official book code (PyTorch + `d2l` package) in `.venv/`
- **Rust track**: re-implementing each chapter with the Burn framework (`crates/chXX-*/`)

## Commands
- Python env: `source .venv/bin/activate` (uv-managed, Python 3.12)
- Install Python deps: `uv pip install torch torchvision jupyterlab matplotlib pandas && uv pip install --no-deps d2l` (d2l **must** use `--no-deps` — it pins pandas 2.0.3 which builds from source on Python 3.12)
- Run a Rust chapter: `cargo run -p <crate-name>` (e.g. `cargo run -p ch02-preliminaries`)
- Launch JupyterLab (Python track): `cargo xtask jupyter`
- Preview the notes book: `cargo xtask book` (requires `cargo install mdbook` once); `cargo xtask book build` for the static site
- Add a chapter crate: `cargo new crates/chNN-slug --name chNN-slug` + `burn = { workspace = true }` in its Cargo.toml
- Add a book chapter: new `.md` in `book/src/` + entry in `book/src/SUMMARY.md`

## Conventions
- The `burn` dependency is pinned once in the workspace root `Cargo.toml` (`[workspace.dependencies]`); chapter crates always use `burn = { workspace = true }`.
- Burn features enabled: `train` (autodiff + training), `ndarray` (CPU backend), `wgpu` (GPU via Vulkan, no CUDA needed), `vision`.
- Chapter crates are simple `fn main()` binaries that mirror the book's sections; comment each section with its d2l.ai section number (e.g. `§2.1`).
- Default backend in examples: CPU `NdArray` (portable, deterministic). Mention `burn::backend::Wgpu` in comments for GPU use (machine has an RTX 3090).
- Keep crates minimal and self-contained; shared utilities only go into a common crate when 2+ chapters need them.

## Gotchas
- First `cargo build` of Burn is slow (wgpu is large); later builds are incremental.
- Do not commit `.venv/`, `target/`, or downloaded datasets (see `.gitignore`).

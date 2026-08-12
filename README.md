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
source .venv/bin/activate
jupyter lab            # open the book's notebooks / write your own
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

### Adding the next chapter

```bash
cargo new crates/ch03-linear-networks --name ch03-linear-networks
# add `burn = { workspace = true }` to its Cargo.toml, then:
cargo run -p ch03-linear-networks
```

### Using the GPU in Rust

The default chapter code uses the CPU (`NdArray`) backend for simplicity.
To use the RTX 3090, change the backend type to `burn::backend::Wgpu` —
WGPU talks to the GPU over Vulkan, so no CUDA toolkit install is needed.

## Layout

```
├── .venv/                  # Python environment (uv, Python 3.12)
├── Cargo.toml              # Rust workspace root (burn pinned here)
├── crates/
│   └── ch02-preliminaries/ # d2l.ai Chapter 2 in Burn
└── README.md
```

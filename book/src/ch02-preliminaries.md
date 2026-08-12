# 2. Preliminaries

Corresponds to [d2l.ai Chapter 2](https://d2l.ai/chapter_preliminaries/index.html).
Run the code: `cargo run -p ch02-preliminaries`.

## §2.1 Data Manipulation

### PyTorch → Burn cheat sheet

| PyTorch | Burn |
|---|---|
| `torch.arange(12)` | `Tensor::<B, 1, Int>::arange(0..12, &device)` |
| `x.reshape(3, 4)` | `x.reshape([3, 4])` |
| `torch.zeros((2,3,4))` | `Tensor::zeros([2, 3, 4], &device)` |
| `torch.randn(3, 4)` | `Tensor::random([3, 4], Distribution::Default, &device)` |
| `X[1, 2] = 17` | `x.slice_assign([1..2, 2..3], Tensor::from_floats([[17.0]], &device))` |
| `X[:2, :] = 12` | `x.slice_assign([0..2, 0..4], Tensor::full([2, 4], 12.0, &device))` |

Key differences from PyTorch:

- **Immutability**: Burn tensors are immutable. Assignment returns a *new* tensor (`let x = x.slice_assign(...)`), so there are no aliasing surprises (d2l §2.1.6).
- **No broadcasting in `slice_assign`**: the value's shape must match the selected region exactly — Burn panics with a clear message otherwise.
- **Backend as a type parameter**: `Tensor<B, 2>` means "2-D tensor on backend `B`". Swap `NdArray` (CPU) for `Wgpu` (GPU) and nothing else changes.

## §2.3 Linear Algebra

Dot products are `(x * y).sum()` for 1-D tensors; matrix products use `.matmul(...)`.

## §2.5 Automatic Differentiation

Wrap the backend in `Autodiff<...>`, call `.require_grad()` on the leaf tensor,
then `y.backward()` and `x.grad(&grads)`.

## Full code

This is included live from `crates/ch02-preliminaries/src/main.rs` — it always matches what compiles:

```rust
{{#include ../../crates/ch02-preliminaries/src/main.rs}}
```

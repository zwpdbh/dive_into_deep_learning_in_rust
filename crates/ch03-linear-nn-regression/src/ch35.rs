//! §3.5 Concise Implementation of Linear Regression
//! https://d2l.ai/chapter_linear-regression/linear-regression-concise.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! §3.4 solved this exact problem using ONLY tensors + autodiff. Everything
//! else — parameters, loss, optimizer, parameter updates — was hand-written.
//! That was ~25 lines of boilerplate that every neural network needs.
//!
//! §3.5 replaces that boilerplate with the framework's high-level APIs.
//! THE MATH IS IDENTICAL. Same data, same model, same loss, same SGD, same
//! hyperparameters — only the plumbing is abstracted away:
//!
//!   §3.4 (from scratch)                 §3.5 (concise)              What the abstraction hides
//!   ─────────────────────────────────   ─────────────────────────   ──────────────────────────────
//!   `w`, `b` as raw tensors,            `#[derive(Module)]` struct  parameter allocation, init,
//!   manually created + require_grad     holding a `nn::Linear`      require_grad, forward math
//!
//!   hand-written `squared_loss()`       `burn::nn::loss::MseLoss`   the loss formula itself
//!   + manual `.sum()` + dividing                                    
//!   by batch_size in the SGD step                                  (Mean reduction normalizes
//!                                                                    gradients for you)
//!
//!   hand-written `sgd_step()`:          `burn::optim::Sgd` +        the update rule, the inner-
//!   inner() → arithmetic →              `optim.step()`              backend arithmetic, and the
//!   from_inner().require_grad()                                     fresh-leaf rebuild
//!
//!   manual `w.grad(&grads)` lookups     `GradientsParams`           mapping gradients onto the
//!                                                                   model's parameters
//!
//! The training LOOP itself is unchanged: forward → loss → backward → update.
//! That's the deep-learning constant; everything else is reusable machinery.
//!
//! Run with: cargo run -p d2l-cli -- ch35
//! (For GPU, swap `NdArray` for `burn::backend::Wgpu` — Vulkan, no CUDA needed.)

use crate::{data, dataloader};
use burn::backend::{Autodiff, NdArray};
use burn::module::Module;
use burn::nn::loss::{MseLoss, Reduction};
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::{Tensor, backend::Backend};

/// Training needs gradients, so we use the autodiff-wrapped backend (same as §3.4).
type AdB = Autodiff<NdArray<f32>>;

/// §3.5.1 Defining the Model
///
/// Python (d2l):
///   class LinearRegression(d2l.Module):
///       def __init__(self, lr):
///           super().__init__()
///           self.net = nn.LazyLinear(1)
///           self.net.weight.data.normal_(0, 0.01)
///           self.net.bias.data.fill_(0)
///
///       def forward(self, X):
///           return self.net(X)
///
/// ── Why `#[derive(Module)]`? (the Burn-idiomatic part) ─────────────────────
/// We could train a bare `Linear` layer directly — but a MODEL struct is how
/// Burn (like PyTorch's `nn.Module`) represents networks, and deriving
/// `Module` is what makes the struct *behave* like one. The macro generates
/// the ability to walk every parameter inside the struct (recursively,
/// through nested layers), which is what powers:
///   * `optim.step(lr, model, grads)` — finds & updates ALL parameters,
///     whether there are 2 (here) or 2 billion (a transformer)
///   * `GradientsParams::from_grads(grads, &model)` — maps the gradient map
///     onto the model's parameter IDs automatically
///   * parameter collection for saving/loading checkpoints later
///   * `.valid()` — converting the model to the inference backend
///
/// It also absorbs the FOUR manual steps §3.4 needed:
///   1. allocate w ~ N(0, 0.01) and b = 0 with the right shapes
///   2. mark them .require_grad() so autodiff tracks them
///   3. write the forward math by hand: `x.matmul(w) + b.reshape([1, 1])`
///   4. remember to pass w and b into every forward call
///
/// Two small API differences from the book, worth knowing:
///   * Burn has no "lazy" layers — the input dim (2 features) is required
///     up front, unlike PyTorch's LazyLinear which infers it on first use.
///   * In Rust/Burn style, init happens via Config structs (typed, explicit)
///     rather than by mutating weights after construction.
#[derive(Module, Debug)]
struct LinearRegression<B: Backend> {
    /// The fully-connected layer y = x·Wᵀ + b. `Linear` owns w and b as
    /// `Param<Tensor>` — parameters of a module are tracked by autodiff
    /// automatically (no manual require_grad), and its `forward` handles
    /// the bias broadcasting we spelled out by hand in §3.4.
    net: Linear<B>,
}

impl<B: Backend> LinearRegression<B> {
    /// Constructor — Python's `__init__`. Builds the layer from its Config.
    fn init(device: &B::Device) -> Self {
        Self {
            net: LinearConfig::new(2, 1)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.01,
                })
                .init(device),
        }
    }

    /// Python (d2l): `return self.net(X)`
    ///
    /// Generic over `B: Backend` (not just the autodiff backend) so the SAME
    /// code runs for training (Autodiff<NdArray>) and inference (NdArray) —
    /// matching how PyTorch modules work in both train() and eval() modes.
    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.net.forward(x)
    }
}

pub fn run() {
    let device = <AdB as Backend>::Device::default();

    // Same synthetic data as §3.3/§3.4: y = X·[2, -3.4] + 4.2 + noise.
    let dataset = data::generate::<AdB>(&[2.0, -3.4], 4.2, 1000, 0.01, &device);

    // Python (d2l): model = LinearRegression(lr=0.03)
    let mut model = LinearRegression::<AdB>::init(&device);

    // ── §3.5.2 Defining the Loss Function ────────────────────────────────────
    //
    // Python (d2l): fn = nn.MSELoss()  →  fn(y_hat, y)
    //
    // Replaces §3.4's hand-written `(y_hat - y).powf_scalar(2.0) / 2.0`.
    //
    // IMPORTANT DIFFERENCE that makes the optimizer simpler:
    //   §3.4: per-sample losses (shape (n,1)), then `l.sum().backward()`,
    //         so gradients were scaled by batch_size — and `sgd_step` had to
    //         divide by batch_size to compensate.
    //   §3.5: `Reduction::Mean` averages over the batch up front (this is
    //         also PyTorch MSELoss's default), so gradients come out
    //         correctly scaled and NO batch-size term appears anywhere below.
    //         (This is the practical answer to the book's Exercise 1.)
    let loss_fn = MseLoss::new();

    // ── §3.5.3 Defining the Optimization Algorithm ───────────────────────────
    //
    // Python (d2l): torch.optim.SGD(self.parameters(), self.lr)
    //
    // Replaces §3.4's hand-written `sgd_step`. Recall what that function did:
    //   param.inner()  →  arithmetic on PLAIN tensors (no graph recording)
    //   →  from_inner(updated).require_grad()  (fresh leaf for the next tape)
    //
    // `optim.step()` performs exactly that same dance internally, for ALL
    // parameters of the model at once — plain-backend update math, then a
    // rebuilt model whose parameters are fresh tracked leaves. Writing it by
    // hand once (§3.4) teaches you it's just `param − lr·grad`; using the
    // library version (here) keeps you from re-writing it forever.
    //
    // The optimizer is typed over our MODULE (LinearRegression<AdB>) — this
    // only compiles because `#[derive(Module)]` made the struct a proper
    // Burn module. (Burn's SgdConfig also supports momentum/weight decay via
    // builder methods — same idea as PyTorch's SGD kwargs — unused here.)
    let mut optim = SgdConfig::new().init::<AdB, LinearRegression<AdB>>();

    // Hyperparameters (same values as the book).
    let lr = 0.03;
    let num_epochs = 3;
    let batch_size = 10;

    // ── §3.5.4 Training ──────────────────────────────────────────────────────
    //
    // Python (d2l): trainer.fit(model, data)
    //
    // The loop is IDENTICAL in structure to §3.4 — the abstractions only
    // changed what's inside each step, not the steps themselves:
    //   forward → loss → backward → map grads onto params → update
    println!("=== §3.5 Training with framework components ===");
    for epoch in 0..num_epochs {
        for batch in dataloader::data_iter(dataset.x.clone(), dataset.y.clone(), batch_size) {
            // FORWARD: `model.forward(x)` replaces §3.4's `linreg(x, w, b)` —
            // no more threading w/b through every call; the module carries them.
            let l = loss_fn.forward(model.forward(batch.x), batch.y, Reduction::Mean);

            // BACKWARD: same autodiff as §3.4 — one backward() computes ALL
            // parameter gradients in a single pass. (No .sum() needed: MSE
            // with Mean reduction is already a scalar.)
            let grads = l.backward();

            // GRAD LOOKUP: §3.4 fetched each gradient by hand
            // (`w.grad(&grads)`, `b.grad(&grads)`). GradientsParams does the
            // same lookup for every parameter of the module at once, keyed by
            // the parameter IDs the derive macro registered. Scales to
            // 100M-parameter models.
            let grads = GradientsParams::from_grads(grads, &model);

            // UPDATE: Python's `optimizer.step()`. Consumes the old model,
            // returns the updated one — the move-and-re-arm cycle (plain-tensor
            // arithmetic + fresh tracked leaves, tape reset) happens inside.
            // Rust makes the "old model is gone, here's a new one" explicit
            // via ownership, where Python mutates in place under no_grad().
            model = optim.step(lr, model, grads);
        }

        // Book's epoch-end report: mean loss over the full dataset.
        let train_l = loss_fn.forward(
            model.forward(dataset.x.clone()),
            dataset.y.clone(),
            Reduction::Mean,
        );
        let mean_l: f32 = train_l.into_scalar();
        println!("epoch {}, loss {mean_l:.6}", epoch + 1);
    }

    // ── Book's closing check: did we recover the ground truth? ───────────────
    //
    // Python (d2l):
    //   w, b = model.get_w_b()   # self.net.weight.data, self.net.bias.data
    //   print(f'error in estimating w: {data.w - w.reshape(data.w.shape)}')
    //   print(f'error in estimating b: {data.b - b}')
    //
    // Parameters live inside the `net` layer as `Param<Tensor>`; `.val()`
    // extracts the tensor value (PyTorch's `.data` equivalent). `.bias` is an
    // `Option` because a Linear layer can be configured bias-free — we kept
    // it enabled (the default), hence the expect().
    let w_est = model.net.weight.val();
    let b_est = model.net.bias.as_ref().expect("bias enabled").val();

    let w_err = w_est - dataset.true_w.clone();
    let b_err: f32 = (b_est - dataset.true_b).into_scalar();

    println!("\nerror in estimating w:\n{w_err:.4}");
    println!("error in estimating b: {b_err:.4}");
    println!("(true w = [2, -3.4], true b = {})", dataset.true_b);
}

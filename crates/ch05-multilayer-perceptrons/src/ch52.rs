//! §5.2 Implementation of Multilayer Perceptrons
//! https://d2l.ai/chapter_multilayer-perceptrons/mlp-implementation.html
//! (with §5.1's activation functions folded in as helpers)
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! §4.4/§4.5's softmax regression is LINEAR: one affine map X·W + b. Its
//! capacity is limited by that. The fix (§5.1): stack affine maps with a
//! NONLINEAR activation σ between them:
//!
//!   H = σ(X·W₁ + b₁)      ← hidden layer (§5.1.1)
//!   O = H·W₂ + b₂         ← output logits
//!
//! Without σ the two matrices would collapse into one (W₂W₁) — stacking
//! affines gains nothing. σ is what makes depth meaningful. §5.1.2's menu:
//!     relu(x)    = max(x, 0)            ← the default choice; cheap, sparse
//!     sigmoid(x) = 1 / (1 + e⁻ˣ)        ← squashes to (0,1); saturates
//!     tanh(x)    = (eˣ − e⁻ˣ)/(eˣ + e⁻ˣ) ← squashes to (−1,1); 0-centered
//!
//! Same dataset (Fashion-MNIST), same SGD loop as chapter 4 — the only new
//! machinery is one more matrix and a clamp. Again BOTH ways:
//!   1. FROM SCRATCH: 4 parameter tensors, manual ReLU, manual CE, manual SGD.
//!   2. CONCISE: two `nn::Linear` + `burn::tensor::activation::relu`.
//!
//! Run with: cargo run -p d2l-cli -- ch52
//! (Backend switch lives in lib.rs: Wgpu/GPU by default, NdArray<f32> for CPU.)

use crate::AdB;
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Distribution, Int, Tensor};
use d2l_common::{dataloader, fashion_mnist as data};

/// The gradient map returned by `loss.backward()`.
type Grads = <AdB as AutodiffBackend>::Gradients;

// Hyperparameters — same values as the book.
const NUM_HIDDENS: usize = 256;
const BATCH_SIZE: usize = 256;
const LR: f64 = 0.1;
const NUM_EPOCHS: usize = 10;

// ── §5.1.2 Activation Functions (from scratch) ──────────────────────────────

/// Python (d2l):  def relu(X): return torch.clamp(X, min=0)
fn relu<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    x.clamp_min(0.0) // kills negative pre-activations; gradient is 0 or 1
}

/// Python (d2l):  def sigmoid(X): return 1 / (1 + torch.exp(-X))
fn sigmoid<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    ((-x).exp() + 1.0).recip() // 1 / (1 + e⁻ˣ), squashes to (0, 1)
}

/// Hyperbolic tangent — Burn ships it as a built-in (like torch.tanh).
fn tanh<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    x.tanh()
}

// ── §5.2.1 Implementation from Scratch ──────────────────────────────────────

/// All four parameters of the MLP, bundled so the manual SGD step stays tidy.
struct MlpParams {
    w1: Tensor<AdB, 2>, // (784, 256)
    b1: Tensor<AdB, 2>, // (1, 256)
    w2: Tensor<AdB, 2>, // (256, 10)
    b2: Tensor<AdB, 2>, // (1, 10)
}

/// Python (d2l):
///   def forward(self, X):
///       X = X.reshape((-1, self.num_inputs))
///       H = relu(torch.matmul(X, self.W1) + self.b1)
///       return torch.matmul(H, self.W2) + self.b2
///
/// Images arrive as (n, 1, 28, 28) — exactly like the book, the flatten
/// happens here at the top of forward, not in the data pipeline.
fn mlp_forward(x: Tensor<AdB, 4>, p: &MlpParams) -> Tensor<AdB, 2> {
    let n = x.dims()[0];
    let x = x.reshape([n, data::NUM_FEATURES]); // X.reshape((-1, num_inputs))
    let h = relu(x.matmul(p.w1.clone()) + p.b1.clone()); // (n,256)
    h.matmul(p.w2.clone()) + p.b2.clone() // logits (n,10) 
}

/// Cross-entropy straight from LOGITS via the log-sum-exp trick:
///   CE = −o_y + log Σₖ exp(oₖ)  =  −o_y + max + log Σₖ exp(oₖ − max)
/// Stable by construction (no large exp), and no softmax probabilities are
/// ever materialized. Per-sample losses, shape (n,1) — like the book's
/// nn.CrossEntropyLoss(reduction='none').
fn cross_entropy_from_logits(logits: Tensor<AdB, 2>, y: Tensor<AdB, 1, Int>) -> Tensor<AdB, 2> {
    let n = logits.dims()[0] as i32;
    let row_max = logits.clone().max_dim(1); // (n,1)
    let shifted = logits.clone() - row_max.clone();
    let lse = shifted.exp().sum_dim(1).log() + row_max; // log Σ exp(o), (n,1)
    let o_true = logits.gather(1, y.reshape([n, 1])); // o_y, (n,1)
    lse - o_true
}

/// One manual SGD step on all parameters (the §3.4 dance, now ×4).
fn sgd_step(p: MlpParams, grads: &Grads) -> MlpParams {
    fn upd<const D: usize>(param: Tensor<AdB, D>, grads: &Grads) -> Tensor<AdB, D> {
        let g = param.grad(grads).expect("param requires grad");
        Tensor::from_inner(param.inner() - g.mul_scalar(LR)).require_grad()
    }
    MlpParams {
        w1: upd(p.w1, grads),
        b1: upd(p.b1, grads),
        w2: upd(p.w2, grads),
        b2: upd(p.b2, grads),
    }
}

/// Chunked test-set evaluation: the dataset lives on the host, so we upload
/// one slice at a time (the whole test set as one tensor would be a 31 MB
/// buffer — fine — but the pattern scales; the 188 MB training set is NOT
/// fine as a single wgpu buffer, which is why training uploads per-batch).
fn test_accuracy(
    test: &data::Split,
    device: &Device<AdB>,
    forward: impl Fn(Tensor<AdB, 4>) -> Tensor<AdB, 2>,
) -> f32 {
    let n = test.images.dims()[0];
    let mut correct = 0.0f32;
    for start in (0..n).step_by(1000) {
        let len = 1000.min(n - start);
        let x = dataloader::to_backend(test.images.clone().narrow(0, start, len), device);
        let y = dataloader::to_backend_int(test.labels.clone().narrow(0, start, len), device);
        let logits = forward(x);
        let bs = logits.dims()[0] as i32;
        let hits: f32 = logits
            .argmax(1)
            .equal(y.reshape([bs, 1]))
            .float()
            .sum()
            .into_scalar();
        correct += hits;
    }
    correct / n as f32
}

fn train_scratch(train: &data::Split, test: &data::Split, device: &Device<AdB>) {
    // Book: W ~ N(0, 0.01²), b = 0.
    let mut params = MlpParams {
        w1: Tensor::random(
            [data::NUM_FEATURES, NUM_HIDDENS],
            Distribution::Normal(0.0, 0.01),
            device,
        )
        .require_grad(),
        b1: Tensor::zeros([1, NUM_HIDDENS], device).require_grad(),
        w2: Tensor::random(
            [NUM_HIDDENS, data::NUM_CLASSES],
            Distribution::Normal(0.0, 0.01),
            device,
        )
        .require_grad(),
        b2: Tensor::zeros([1, data::NUM_CLASSES], device).require_grad(),
    };

    for epoch in 0..NUM_EPOCHS {
        let mut loss_sum = 0.0f32;
        let mut n_samples = 0usize;
        for host_batch in
            dataloader::data_iter(train.images.clone(), train.labels.clone(), BATCH_SIZE)
        {
            // CPU → GPU upload of this minibatch (PyTorch's `.to(device)`).
            let x = dataloader::to_backend(host_batch.x, device);
            let y = dataloader::to_backend_int(host_batch.y, device);

            let logits = mlp_forward(x, &params);
            let l = cross_entropy_from_logits(logits, y.clone()).mean();

            let bs = y.dims()[0];
            loss_sum += l.clone().into_scalar() * bs as f32;
            n_samples += bs;

            let grads = l.backward();
            params = sgd_step(params, &grads);
        }
        println!(
            "epoch {}, train loss {:.4}",
            epoch + 1,
            loss_sum / n_samples as f32
        );
    }

    let acc = test_accuracy(test, device, |x| mlp_forward(x, &params));
    println!("scratch  test accuracy: {acc:.3}");
}

// ── §5.2.2 Concise Implementation ───────────────────────────────────────────
//
// Python (d2l):
//   class MLP(d2l.Classifier):
//       def __init__(self, num_outputs, num_hiddens, lr):
//           super().__init__()
//           self.net = nn.Sequential(nn.Flatten(), nn.LazyLinear(num_hiddens),
//                                    nn.ReLU(), nn.LazyLinear(num_outputs))
//
// A `#[derive(Module)]` struct with two `Linear` fields IS Burn's Sequential
// for this case — the forward() spells out what Sequential chains implicitly.
// Burn 0.21 has no `nn::Flatten` module, so `nn.Flatten()` becomes a reshape
// at the top of forward().

#[derive(Module, Debug)]
struct Mlp<B: Backend> {
    hidden: Linear<B>,
    out: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    fn init(device: &Device<B>) -> Self {
        let init = Initializer::Normal {
            mean: 0.0,
            std: 0.01,
        };
        Self {
            hidden: LinearConfig::new(data::NUM_FEATURES, NUM_HIDDENS)
                .with_initializer(init.clone())
                .init(device),
            out: LinearConfig::new(NUM_HIDDENS, data::NUM_CLASSES)
                .with_initializer(init)
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        let n = x.dims()[0];
        let x = x.reshape([n, data::NUM_FEATURES]); // the book's nn.Flatten()
        let h = burn::tensor::activation::relu(self.hidden.forward(x));
        self.out.forward(h) // raw logits, as CrossEntropyLoss expects
    }
}

fn train_concise(train: &data::Split, test: &data::Split, device: &Device<AdB>) {
    let mut model = Mlp::<AdB>::init(device);
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let mut optim = SgdConfig::new().init::<AdB, Mlp<AdB>>();

    for epoch in 0..NUM_EPOCHS {
        let mut loss_sum = 0.0f32;
        let mut n_batches = 0usize;
        for host_batch in
            dataloader::data_iter(train.images.clone(), train.labels.clone(), BATCH_SIZE)
        {
            let x = dataloader::to_backend(host_batch.x, device);
            let y = dataloader::to_backend_int(host_batch.y, device);
            let l = loss_fn.forward(model.forward(x), y);
            loss_sum += l.clone().into_scalar();
            n_batches += 1;
            let grads = GradientsParams::from_grads(l.backward(), &model);
            model = optim.step(LR, model, grads);
        }
        println!(
            "epoch {}, train loss {:.4}",
            epoch + 1,
            loss_sum / n_batches as f32
        );
    }

    let acc = test_accuracy(test, device, |x| model.forward(x));
    println!("concise  test accuracy: {acc:.3}");
}

pub fn run() {
    let device = Device::<AdB>::default();

    // §5.1.2 mini-demo: the three activation functions at a few points
    // (the book plots curves; a small table is the terminal equivalent).
    println!("=== §5.1.2 Activation functions ===");
    println!("{:>6} {:>8} {:>8} {:>8}", "x", "relu", "sigmoid", "tanh");
    for &v in &[-2.0f32, -1.0, 0.0, 1.0, 2.0] {
        let x = Tensor::<AdB, 2>::from_floats([[v]], &device);
        let r: f32 = relu(x.clone()).into_scalar();
        let s: f32 = sigmoid(x.clone()).into_scalar();
        let t: f32 = tanh(x).into_scalar();
        println!("{v:>6.1} {r:>8.3} {s:>8.3} {t:>8.3}");
    }

    // Dataset stays on the host; minibatches are uploaded per step (the full
    // training set would be a single 188 MB buffer — over wgpu's limit).
    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    println!("\n=== §5.2.1 MLP from scratch (784→{NUM_HIDDENS}→10, Fashion-MNIST) ===");
    train_scratch(&dataset.train, &dataset.test, &device);

    println!("\n=== §5.2.2 MLP concise (same architecture, framework parts) ===");
    train_concise(&dataset.train, &dataset.test, &device);
}

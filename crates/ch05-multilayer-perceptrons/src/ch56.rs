//! §5.6 Dropout
//! https://d2l.ai/chapter_multilayer-perceptrons/dropout.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! §3.7 regularized by penalizing WEIGHT size. Dropout regularizes by
//! injecting NOISE into the computation itself: during training, each hidden
//! activation is randomly zeroed with probability p, and the survivors are
//! scaled by 1/(1−p) so expectations are preserved:
//!
//!   h′ = 0            with probability p
//!      = h / (1−p)     otherwise          ⇒  E[h′] = h
//!
//! The network can no longer rely on any single unit (no co-adaptation), which
//! flattens the learned function and improves generalization. At TEST time
//! dropout is OFF — the model uses every unit, unchanged.
//!
//! Again both ways: a hand-written `dropout_layer` (the book's version, mask
//! + rescale) on a from-scratch 3-layer MLP, then Burn's `nn::Dropout`.
//!
//! Run with: cargo run -p d2l-cli -- ch56
//! (Backend switch lives in lib.rs: Wgpu/GPU by default, NdArray<f32> for CPU.)

use crate::AdB;
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Dropout, DropoutConfig, Initializer, Linear, LinearConfig};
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
const LR: f64 = 0.5; // higher than §5.2's 0.1 — dropout's noise needs it
const NUM_EPOCHS: usize = 10;
const DROPOUT1: f64 = 0.2; // after the first hidden layer
const DROPOUT2: f64 = 0.5; // after the second

// ── §5.6.2 Dropout from scratch ─────────────────────────────────────────────
//
// Python (d2l):
//   def dropout_layer(X, dropout):
//       assert 0 <= dropout <= 1
//       if dropout == 1: return torch.zeros_like(X)
//       mask = (torch.rand(X.shape) > dropout).float()
//       return mask * X / (1.0 - dropout)
fn dropout_layer<B: Backend>(x: Tensor<B, 2>, dropout: f64) -> Tensor<B, 2> {
    assert!((0.0..=1.0).contains(&dropout));
    if dropout == 1.0 {
        return Tensor::zeros_like(&x);
    }
    if dropout == 0.0 {
        return x; // fast path: mask would be all-ones anyway
    }
    // Uniform(0,1) > p  ⇔  keep with probability 1−p (book's `torch.rand > dropout`).
    let mask = Tensor::<B, 2>::random_like(&x, Distribution::Uniform(0.0, 1.0))
        .greater_elem(dropout)
        .float();
    x * mask / (1.0 - dropout as f32)
}

// ── §5.6.3 MLP with dropout, from scratch ───────────────────────────────────

/// Six parameter tensors for the 784→256→256→10 MLP.
struct MlpParams {
    w1: Tensor<AdB, 2>,
    b1: Tensor<AdB, 2>,
    w2: Tensor<AdB, 2>,
    b2: Tensor<AdB, 2>,
    w3: Tensor<AdB, 2>,
    b3: Tensor<AdB, 2>,
}

fn init_params(device: &Device<AdB>) -> MlpParams {
    let normal = |shape: [usize; 2]| {
        Tensor::<AdB, 2>::random(shape, Distribution::Normal(0.0, 0.01), device).require_grad()
    };
    let zeros = |shape: [usize; 2]| Tensor::<AdB, 2>::zeros(shape, device).require_grad();
    MlpParams {
        w1: normal([data::NUM_FEATURES, NUM_HIDDENS]),
        b1: zeros([1, NUM_HIDDENS]),
        w2: normal([NUM_HIDDENS, NUM_HIDDENS]),
        b2: zeros([1, NUM_HIDDENS]),
        w3: normal([NUM_HIDDENS, data::NUM_CLASSES]),
        b3: zeros([1, data::NUM_CLASSES]),
    }
}

/// Python (d2l):
///   def forward(self, X):
///       X = X.reshape((-1, self.num_inputs))
///       H1 = relu(X @ self.W1 + self.b1)
///       if self.training: H1 = dropout_layer(H1, self.dropout1)
///       H2 = relu(H1 @ self.W2 + self.b2)
///       if self.training: H2 = dropout_layer(H2, self.dropout2)
///       return H2 @ self.W3 + self.b3
///
/// Rust has no implicit `self.training` flag (Burn's Learner manages that);
/// our manual loop passes `train` explicitly.
fn mlp_forward(x: Tensor<AdB, 4>, p: &MlpParams, train: bool) -> Tensor<AdB, 2> {
    let n = x.dims()[0];
    let x = x.reshape([n, data::NUM_FEATURES]); // X.reshape((-1, num_inputs))
    let mut h1 = (x.matmul(p.w1.clone()) + p.b1.clone()).clamp_min(0.0);
    if train {
        h1 = dropout_layer(h1, DROPOUT1);
    }
    let mut h2 = (h1.matmul(p.w2.clone()) + p.b2.clone()).clamp_min(0.0);
    if train {
        h2 = dropout_layer(h2, DROPOUT2);
    }
    h2.matmul(p.w3.clone()) + p.b3.clone()
}

/// Cross-entropy from logits via log-sum-exp (same hand-rolled loss as ch52).
fn cross_entropy_from_logits(logits: Tensor<AdB, 2>, y: Tensor<AdB, 1, Int>) -> Tensor<AdB, 2> {
    let n = logits.dims()[0] as i32;
    let row_max = logits.clone().max_dim(1);
    let shifted = logits.clone() - row_max.clone();
    let lse = shifted.exp().sum_dim(1).log() + row_max;
    let o_true = logits.gather(1, y.reshape([n, 1]));
    lse - o_true
}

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
        w3: upd(p.w3, grads),
        b3: upd(p.b3, grads),
    }
}

/// Chunked test-set evaluation (dataset lives on the host; upload one slice
/// at a time — see ch52 for why a single full-set GPU buffer is not an option).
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
    let mut params = init_params(device);

    for epoch in 0..NUM_EPOCHS {
        let mut loss_sum = 0.0f32;
        let mut n_samples = 0usize;
        for host_batch in
            dataloader::data_iter(train.images.clone(), train.labels.clone(), BATCH_SIZE)
        {
            let x = dataloader::to_backend(host_batch.x, device);
            let y = dataloader::to_backend_int(host_batch.y, device);
            let logits = mlp_forward(x, &params, /* train = */ true);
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

    // Eval: train=false ⇒ dropout OFF (identity), like PyTorch's model.eval().
    let acc = test_accuracy(test, device, |x| mlp_forward(x, &params, false));
    println!("scratch  test accuracy: {acc:.3}");
}

// ── §5.6.4 Concise Implementation ───────────────────────────────────────────
//
// Python (d2l):
//   self.net = nn.Sequential(nn.Flatten(), nn.LazyLinear(256), nn.ReLU(),
//                            nn.Dropout(dropout_1), nn.LazyLinear(256), nn.ReLU(),
//                            nn.Dropout(dropout_2), nn.LazyLinear(10))

#[derive(Module, Debug)]
struct DropoutMlp<B: Backend> {
    hidden1: Linear<B>,
    drop1: Dropout,
    hidden2: Linear<B>,
    drop2: Dropout,
    out: Linear<B>,
}

impl<B: Backend> DropoutMlp<B> {
    fn init(device: &Device<B>) -> Self {
        let init = Initializer::Normal {
            mean: 0.0,
            std: 0.01,
        };
        Self {
            hidden1: LinearConfig::new(data::NUM_FEATURES, NUM_HIDDENS)
                .with_initializer(init.clone())
                .init(device),
            drop1: DropoutConfig::new(DROPOUT1).init(),
            hidden2: LinearConfig::new(NUM_HIDDENS, NUM_HIDDENS)
                .with_initializer(init.clone())
                .init(device),
            drop2: DropoutConfig::new(DROPOUT2).init(),
            out: LinearConfig::new(NUM_HIDDENS, data::NUM_CLASSES)
                .with_initializer(init)
                .init(device),
        }
    }

    /// Same explicit train/eval split as the scratch version: Burn's Dropout
    /// applies the mask on every forward() call, so WE decide when to call it.
    /// (Burn's `Learner` would do this automatically via Module::valid().)
    fn forward(&self, x: Tensor<B, 4>, train: bool) -> Tensor<B, 2> {
        let n = x.dims()[0];
        let x = x.reshape([n, data::NUM_FEATURES]); // the book's nn.Flatten()
        let mut h = burn::tensor::activation::relu(self.hidden1.forward(x));
        if train {
            h = self.drop1.forward(h);
        }
        let mut h = burn::tensor::activation::relu(self.hidden2.forward(h));
        if train {
            h = self.drop2.forward(h);
        }
        self.out.forward(h)
    }
}

fn train_concise(train: &data::Split, test: &data::Split, device: &Device<AdB>) {
    let mut model = DropoutMlp::<AdB>::init(device);
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let mut optim = SgdConfig::new().init::<AdB, DropoutMlp<AdB>>();

    for epoch in 0..NUM_EPOCHS {
        let mut loss_sum = 0.0f32;
        let mut n_batches = 0usize;
        for host_batch in
            dataloader::data_iter(train.images.clone(), train.labels.clone(), BATCH_SIZE)
        {
            let x = dataloader::to_backend(host_batch.x, device);
            let y = dataloader::to_backend_int(host_batch.y, device);
            let l = loss_fn.forward(model.forward(x, true), y);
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

    let acc = test_accuracy(test, device, |x| model.forward(x, false));
    println!("concise  test accuracy: {acc:.3}");
}

pub fn run() {
    let device = Device::<AdB>::default();

    // Book's sanity check (§5.6.2): dropout at p = 0, 0.5, 1 on a fixed input.
    println!("=== §5.6.2 dropout_layer on a 2×8 input ===");
    let x = Tensor::<AdB, 2>::from_floats(
        [
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        ],
        &device,
    );
    println!("p=0.0 (identity):\n{}", dropout_layer(x.clone(), 0.0));
    println!(
        "p=0.5 (~half zeroed, rest ×2):\n{}",
        dropout_layer(x.clone(), 0.5)
    );
    println!("p=1.0 (all zeroed):\n{}", dropout_layer(x.clone(), 1.0));

    // Dataset stays on the host; minibatches are uploaded per step.
    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    println!("\n=== §5.6.3 MLP with dropout from scratch (784→256→256→10) ===");
    train_scratch(&dataset.train, &dataset.test, &device);

    println!("\n=== §5.6.4 MLP with dropout, concise (nn::Dropout) ===");
    train_concise(&dataset.train, &dataset.test, &device);
}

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
//! Both train via the shared `d2l_common::trainer::Trainer` — and dropout is
//! WHY the `ImageClassifier` trait has a separate `forward_train` (defaulting
//! to `forward`): it is the Rust spelling of the book's `if self.training:`.
//!
//! Run with: cargo run -p d2l-cli -- ch56
//! (Backend switch lives in lib.rs: Wgpu/GPU by default, NdArray<f32> for CPU.)

use crate::AdB;
use burn::module::{Module, Param};
use burn::nn::{Dropout, DropoutConfig, Initializer, Linear, LinearConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Distribution, Int, Tensor};
use d2l_common::fashion_mnist as data;
use d2l_common::trainer::{ImageClassifier, Trainer};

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

/// Six raw parameter tensors for the 784→256→256→10 MLP, registered as a
/// `Module` so the trainer's SGD can find and update them (same pattern as
/// ch52's `MlpScratch`).
#[derive(Module, Debug)]
struct MlpDropoutScratch<B: Backend> {
    w1: Param<Tensor<B, 2>>, // (784, 256)
    b1: Param<Tensor<B, 2>>, // (1, 256)
    w2: Param<Tensor<B, 2>>, // (256, 256)
    b2: Param<Tensor<B, 2>>, // (1, 256)
    w3: Param<Tensor<B, 2>>, // (256, 10)
    b3: Param<Tensor<B, 2>>, // (1, 10)
}

impl<B: Backend> MlpDropoutScratch<B> {
    /// Book: W ~ N(0, 0.01²), b = 0.
    fn init(device: &Device<B>) -> Self {
        let normal =
            |shape: [usize; 2]| Tensor::random(shape, Distribution::Normal(0.0, 0.01), device);
        let zeros = |shape: [usize; 2]| Tensor::zeros(shape, device);
        Self {
            w1: Param::from_tensor(normal([data::NUM_FEATURES, NUM_HIDDENS])),
            b1: Param::from_tensor(zeros([1, NUM_HIDDENS])),
            w2: Param::from_tensor(normal([NUM_HIDDENS, NUM_HIDDENS])),
            b2: Param::from_tensor(zeros([1, NUM_HIDDENS])),
            w3: Param::from_tensor(normal([NUM_HIDDENS, data::NUM_CLASSES])),
            b3: Param::from_tensor(zeros([1, data::NUM_CLASSES])),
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
    /// The book's implicit `self.training` flag is our explicit `train` bool,
    /// supplied via the trait's `forward`/`forward_train` split below.
    fn mlp(&self, x: Tensor<B, 4>, train: bool) -> Tensor<B, 2> {
        let n = x.dims()[0];
        let x = x.reshape([n, data::NUM_FEATURES]); // X.reshape((-1, num_inputs))
        let mut h1 = (x.matmul(self.w1.val()) + self.b1.val()).clamp_min(0.0);
        if train {
            h1 = dropout_layer(h1, DROPOUT1);
        }
        let mut h2 = (h1.matmul(self.w2.val()) + self.b2.val()).clamp_min(0.0);
        if train {
            h2 = dropout_layer(h2, DROPOUT2);
        }
        h2.matmul(self.w3.val()) + self.b3.val()
    }
}

impl<B: Backend> ImageClassifier<B> for MlpDropoutScratch<B> {
    /// Eval: dropout OFF (identity), like PyTorch's model.eval().
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        self.mlp(x, false)
    }

    /// Training: dropout ON — this override is the whole point of §5.6.
    fn forward_train(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        self.mlp(x, true)
    }

    /// Cross-entropy from logits via log-sum-exp (same hand-rolled loss as
    /// ch52's `MlpScratch`):
    ///   CE = −o_y + log Σₖ exp(oₖ) = −o_y + max + log Σₖ exp(oₖ − max)
    fn loss(&self, logits: Tensor<B, 2>, y: Tensor<B, 1, Int>) -> Tensor<B, 1> {
        let n = logits.dims()[0] as i32;
        let row_max = logits.clone().max_dim(1);
        let shifted = logits.clone() - row_max.clone();
        let lse = shifted.exp().sum_dim(1).log() + row_max;
        let o_true = logits.gather(1, y.reshape([n, 1]));
        (lse - o_true).mean()
    }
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

    /// Burn's Dropout applies the mask on every forward() call, so WE decide
    /// when to call it — via the `forward`/`forward_train` split below.
    /// (Burn's `Learner` would do this automatically via Module::valid().)
    fn mlp(&self, x: Tensor<B, 4>, train: bool) -> Tensor<B, 2> {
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

impl<B: Backend> ImageClassifier<B> for DropoutMlp<B> {
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        self.mlp(x, false) // dropout OFF
    }
    fn forward_train(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        self.mlp(x, true) // dropout ON
    }
    // No `loss` override: the trait default (Burn's fused cross-entropy on
    // logits) is the concise path.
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

    let trainer = Trainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_lr(LR);

    println!("\n=== §5.6.3 MLP with dropout from scratch (784→256→256→10) ===");
    trainer.fit(MlpDropoutScratch::<AdB>::init(&device), &dataset, &device);

    println!("\n=== §5.6.4 MLP with dropout, concise (nn::Dropout) ===");
    trainer.fit(DropoutMlp::<AdB>::init(&device), &dataset, &device);
}

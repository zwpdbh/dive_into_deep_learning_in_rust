//! §7.6 Convolutional Neural Networks (LeNet)
//! https://d2l.ai/chapter_convolutional-neural-networks/lenet.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! LeNet-5 (LeCun et al., 1998 — handwritten-digit recognition) is the first
//! successful CNN, and its skeleton is still the template: conv → nonlinearity
//! → pooling, twice, then an MLP head:
//!
//!   (n,1,28,28) → Conv2d[1→6, k5, pad 2] → sigmoid → AvgPool(2,2)   → (n,6,14,14)
//!               → Conv2d[6→16, k5]       → sigmoid → AvgPool(2,2)   → (n,16,5,5)
//!               → flatten (n,400)
//!               → Linear(400→120) → sigmoid → Linear(120→84) → sigmoid
//!               → Linear(84→10)  ← logits
//!
//! The contrast with ch52's MLP: the MLP's first layer needs 784×256 ≈ 200k
//! weights and learns position-SPECIFIC pixel patterns; the conv layers here
//! need 6·25 + 16·6·25 ≈ 2.6k weights and learn position-INVARIANT patterns.
//!
//! THE MODULARITY PAYOFF: LeNet satisfies the `ImageClassifier` contract
//! (images (n,1,28,28) → logits (n,10)) exactly as written — the shared
//! d2l_common Trainer trains it with zero changes. Same d2l story: the book
//! just does trainer.fit(model, data) with a different model class.
//!
//! Run with: cargo run -p d2l-cli -- ch76
//! (Note: conv layers are much heavier than matmul — this run takes minutes,
//! not seconds, even on the GPU.)

use crate::AdB;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{AvgPool2d, AvgPool2dConfig};
use burn::nn::{Initializer, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Tensor};
use d2l_common::fashion_mnist as data;
use d2l_common::trainer::{ImageClassifier, Trainer};

// Hyperparameters — same values as the book.
const NUM_EPOCHS: usize = 10;
const BATCH_SIZE: usize = 128;
const LR: f64 = 0.1; // plain SGD (d2l.Classifier's default optimizer)

/// Python (d2l):
///   self.net = nn.Sequential(
///       nn.LazyConv2d(6, kernel_size=5, padding=2), nn.Sigmoid(),
///       nn.AvgPool2d(kernel_size=2, stride=2),
///       nn.LazyConv2d(16, kernel_size=5), nn.Sigmoid(),
///       nn.AvgPool2d(kernel_size=2, stride=2),
///       nn.Flatten(),
///       nn.LazyLinear(120), nn.Sigmoid(),
///       nn.LazyLinear(84), nn.Sigmoid(),
///       nn.LazyLinear(num_classes))
///
/// Burn 0.21 has no Sequential/Flatten: the struct fields + the reshape in
/// forward spell the same chain out. (Pools are stateless but still Modules,
/// so they can sit in the struct.)
#[derive(Module, Debug)]
struct LeNet<B: Backend> {
    conv1: Conv2d<B>, // 1→6, k5, pad 2
    pool1: AvgPool2d, // 2×2, stride 2
    conv2: Conv2d<B>, // 6→16, k5
    pool2: AvgPool2d,
    fc1: Linear<B>, // 400→120
    fc2: Linear<B>, // 120→84
    fc3: Linear<B>, // 84→10
}

impl<B: Backend> LeNet<B> {
    fn init(device: &Device<B>) -> Self {
        // Book: `init_cnn` applies Xavier-uniform to every Linear/Conv2d.
        let xavier = || Initializer::XavierUniform { gain: 1.0 };
        Self {
            conv1: Conv2dConfig::new([1, 6], [5, 5])
                .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2))
                .with_initializer(xavier())
                .init(device),
            pool1: AvgPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            conv2: Conv2dConfig::new([6, 16], [5, 5])
                .with_initializer(xavier())
                .init(device),
            pool2: AvgPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            fc1: LinearConfig::new(16 * 5 * 5, 120)
                .with_initializer(xavier())
                .init(device),
            fc2: LinearConfig::new(120, 84)
                .with_initializer(xavier())
                .init(device),
            fc3: LinearConfig::new(84, data::NUM_CLASSES)
                .with_initializer(xavier())
                .init(device),
        }
    }
}

impl<B: Backend> ImageClassifier<B> for LeNet<B> {
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        let x = self.pool1.forward(sigmoid(self.conv1.forward(x))); // (n,6,14,14)
        let x = self.pool2.forward(sigmoid(self.conv2.forward(x))); // (n,16,5,5)
        let n = x.dims()[0];
        let x = x.reshape([n, 16 * 5 * 5]); // the book's nn.Flatten()
        let x = sigmoid(self.fc2.forward(sigmoid(self.fc1.forward(x))));
        self.fc3.forward(x) // logits
    }
    // No loss / forward_train overrides: default cross-entropy, no dropout.
}

/// The book's shape walkthrough: one dummy image through each block.
fn shape_walkthrough(device: &Device<AdB>) {
    let model = LeNet::<AdB>::init(device);
    let x = Tensor::<AdB, 4>::zeros([1, 1, 28, 28], device);
    let mut x = sigmoid(model.conv1.forward(x));
    println!("conv1+sigmoid : {:?}", x.dims());
    x = model.pool1.forward(x);
    println!("pool1         : {:?}", x.dims());
    x = sigmoid(model.conv2.forward(x));
    println!("conv2+sigmoid : {:?}", x.dims());
    x = model.pool2.forward(x);
    println!("pool2         : {:?}", x.dims());
    let n = x.dims()[0];
    let x = x.reshape([n, 16 * 5 * 5]);
    println!("flatten       : {:?}", x.dims());
    let x = sigmoid(model.fc1.forward(x));
    println!("fc1+sigmoid   : {:?}", x.dims());
    let x = sigmoid(model.fc2.forward(x));
    println!("fc2+sigmoid   : {:?}", x.dims());
    let x = model.fc3.forward(x);
    println!("fc3 (logits)  : {:?}", x.dims());
}

pub fn run() {
    let device = Device::<AdB>::default();

    println!("=== §7.6 LeNet-5: layer-by-layer shapes (28×28 input) ===");
    shape_walkthrough(&device);

    // Dataset stays on the host; minibatches are uploaded per step.
    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    // Python (d2l):
    //   trainer = d2l.Trainer(max_epochs=10)
    //   data = d2l.FashionMNIST(batch_size=128)
    //   trainer.fit(LeNet(lr=0.1), data)
    println!(
        "\n=== §7.6 LeNet on Fashion-MNIST (SGD lr={LR}, batch {BATCH_SIZE}, {NUM_EPOCHS} epochs) ==="
    );
    let trainer = Trainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_lr(LR);
    trainer.fit(LeNet::<AdB>::init(&device), &dataset, &device);

    println!("\nCompare with ch52's MLP (~0.85 test acc): the CNN should land");
    println!("noticeably higher (~0.90) with FAR fewer conv-side parameters.");
}

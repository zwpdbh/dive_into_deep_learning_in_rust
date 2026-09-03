//! §8.3 Network in Network (NiN)
//! https://d2l.ai/chapter_convolutional-modern/nin.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! Two ideas, both still everywhere:
//!
//! 1. THE 1×1 CONVOLUTION: a conv with kernel [1,1] sees no spatial
//!    neighborhood — it is a per-pixel MLP over the CHANNEL axis. It mixes
//!    channels and adds nonlinearity without touching spatial structure.
//!    A "NiN block" is one normal conv followed by two 1×1 convs:
//!      conv(k×k) → ReLU → conv(1×1) → ReLU → conv(1×1) → ReLU
//!
//! 2. GLOBAL AVERAGE POOLING (GAP): instead of flatten + a giant fc head
//!    (LeNet's fc layers hold ~99% of its weights), average each channel's
//!    whole h×w map down to one number, then a tiny Linear over channels.
//!    THE PAYOFF: the classifier input is just `channels` — the network
//!    accepts ANY input size. No more hard-coded `16*5*5` (ch76's coupling).
//!
//! Burn: `AdaptiveAvgPool2dConfig::new([1, 1])` is GAP — "adaptive" = the
//! pool size is derived from the input so the output is exactly 1×1.
//!
//! Book deviation: the book's first NiN block is conv 11×11 stride 4 for
//! 224×224 inputs; at 28×28 we use 5×5 stride 1 pad "same". Everything else
//! (channels 96→256→384→10, max-pool 3×3/2, dropout 0.5, GAP head) is the
//! book's.
//!
//! Run with: cargo run -p d2l-cli -- ch83

use crate::AdB;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig, MaxPool2d, MaxPool2dConfig};
use burn::nn::{Dropout, DropoutConfig, Initializer, PaddingConfig2d};
use burn::tensor::activation::relu;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Tensor};
use d2l_common::fashion_mnist as data;
use d2l_common::trainer::{ImageClassifier, Trainer};

// Hyperparameters — the book's values.
const NUM_EPOCHS: usize = 10;
const BATCH_SIZE: usize = 128;
const LR: f64 = 0.1;
const DROPOUT: f64 = 0.5;

/// Python (d2l):
///   def nin_block(out_channels, kernel_size, strides, padding):
///       return nn.Sequential(
///           nn.LazyConv2d(out_channels, kernel_size, strides, padding), nn.ReLU(),
///           nn.LazyConv2d(out_channels, kernel_size=1), nn.ReLU(),
///           nn.LazyConv2d(out_channels, kernel_size=1), nn.ReLU())
///
/// The two 1×1 convs are a per-pixel MLP over channels — spatial shape is
/// untouched by them; only `conv` (and pooling outside) moves pixels around.
#[derive(Module, Debug)]
struct NinBlock<B: Backend> {
    conv: Conv2d<B>, // the spatial conv: k×k, given stride/padding
    cc1: Conv2d<B>,  // 1×1: channel mixing
    cc2: Conv2d<B>,  // 1×1: channel mixing
}

impl<B: Backend> NinBlock<B> {
    fn init(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: PaddingConfig2d,
        device: &Device<B>,
    ) -> Self {
        let xavier = Initializer::XavierUniform { gain: 1.0 };
        Self {
            conv: Conv2dConfig::new([in_channels, out_channels], kernel_size)
                .with_stride(stride)
                .with_padding(padding)
                .with_initializer(xavier.clone())
                .init(device),
            cc1: Conv2dConfig::new([out_channels, out_channels], [1, 1])
                .with_initializer(xavier.clone())
                .init(device),
            cc2: Conv2dConfig::new([out_channels, out_channels], [1, 1])
                .with_initializer(xavier)
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let x = relu(self.conv.forward(x));
        let x = relu(self.cc1.forward(x));
        relu(self.cc2.forward(x))
    }
}

/// Python (d2l) — the full NiN (book values in parens; ours at 28×28):
///   nin_block(96, kernel_size=11, strides=4, padding=0)   ← ours: 5×5, s1, same
///   nn.MaxPool2d(3, stride=2)
///   nin_block(256, kernel_size=5, strides=1, padding=2)
///   nn.MaxPool2d(3, stride=2)
///   nin_block(384, kernel_size=3, strides=1, padding=1)
///   nn.MaxPool2d(3, stride=2)
///   nn.Dropout(0.5)
///   nin_block(10, kernel_size=3, strides=1, padding=1)    ← one map PER CLASS
///   nn.AdaptiveAvgPool2d((1, 1))                          ← GAP
///   nn.Flatten()
///
/// No fc head at all: the last block outputs exactly `num_classes` channel
/// maps, and GAP turns each into one logit.
#[derive(Module, Debug)]
struct NiN<B: Backend> {
    b1: NinBlock<B>, // 1→96,   5×5 s1 same
    p1: MaxPool2d,   // 3×3, s2
    b2: NinBlock<B>, // 96→256, 5×5 s1 same
    p2: MaxPool2d,
    b3: NinBlock<B>, // 256→384, 3×3 s1 same
    p3: MaxPool2d,
    drop: Dropout,
    b4: NinBlock<B>, // 384→10 (num_classes), 3×3 s1 same
    gap: AdaptiveAvgPool2d,
}

impl<B: Backend> NiN<B> {
    fn init(device: &Device<B>) -> Self {
        let pool = || MaxPool2dConfig::new([3, 3]).with_strides([2, 2]).init();
        Self {
            b1: NinBlock::init(1, 96, [5, 5], [1, 1], PaddingConfig2d::Same, device),
            p1: pool(),
            b2: NinBlock::init(96, 256, [5, 5], [1, 1], PaddingConfig2d::Same, device),
            p2: pool(),
            b3: NinBlock::init(256, 384, [3, 3], [1, 1], PaddingConfig2d::Same, device),
            p3: pool(),
            drop: DropoutConfig::new(DROPOUT).init(),
            b4: NinBlock::init(
                384,
                data::NUM_CLASSES,
                [3, 3],
                [1, 1],
                PaddingConfig2d::Same,
                device,
            ),
            gap: AdaptiveAvgPool2dConfig::new([1, 1]).init(), // ← the GAP head
        }
    }

    /// train flag for dropout, ch56's pattern (Burn's Dropout has no mode
    /// flag of its own — it applies the mask whenever called on an autodiff
    /// backend, so WE gate it).
    fn classify(&self, x: Tensor<B, 4>, train: bool) -> Tensor<B, 2> {
        let x = self.p1.forward(self.b1.forward(x));
        let x = self.p2.forward(self.b2.forward(x));
        let x = self.p3.forward(self.b3.forward(x));
        let x = if train { self.drop.forward(x) } else { x };
        let x = self.b4.forward(x); // (n, 10, h, w) — h,w depend on input size
        let x = self.gap.forward(x); // (n, 10, 1, 1) — ALWAYS, whatever h,w were
        let n = x.dims()[0];
        x.reshape([n, data::NUM_CLASSES])
    }
}

impl<B: Backend> ImageClassifier<B> for NiN<B> {
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        self.classify(x, false)
    }
    fn forward_train(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        self.classify(x, true)
    }
}

/// Shape walkthrough on the native 28×28, then THE POINT OF THE SECTION:
/// the SAME weights run on 32×32 and 64×64 inputs — GAP makes the classifier
/// head input-size agnostic (contrast ch76's hard-coded 16·5·5).
fn shape_walkthrough(device: &Device<AdB>) {
    let model = NiN::<AdB>::init(device);
    let x = Tensor::<AdB, 4>::zeros([1, 1, 28, 28], device);
    println!("input          : {:?}", x.dims());
    let x = model.b1.forward(x);
    println!("nin block 1    : {:?}", x.dims());
    let x = model.p1.forward(x);
    println!("maxpool 3x3/2  : {:?}", x.dims());
    let x = model.b2.forward(x);
    println!("nin block 2    : {:?}", x.dims());
    let x = model.p2.forward(x);
    println!("maxpool 3x3/2  : {:?}", x.dims());
    let x = model.b3.forward(x);
    println!("nin block 3    : {:?}", x.dims());
    let x = model.p3.forward(x);
    println!("maxpool 3x3/2  : {:?}", x.dims());
    let x = model.b4.forward(x);
    println!("nin block 4    : {:?}  (one map per class)", x.dims());
    let x = model.gap.forward(x);
    println!("global avgpool : {:?}", x.dims());

    println!("\nSame model, other input sizes (GAP absorbs them all):");
    for size in [28, 32, 64, 96] {
        let x = Tensor::<AdB, 4>::zeros([1, 1, size, size], device);
        let logits = model.forward(x);
        println!("  input {size:>2}x{size:<2} → logits {:?}", logits.dims());
    }
}

pub fn run() {
    let device = Device::<AdB>::default();

    println!("=== §8.3 NiN: layer-by-layer shapes (28×28 input) ===");
    shape_walkthrough(&device);

    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    println!(
        "\n=== §8.3 NiN on Fashion-MNIST (SGD lr={LR}, batch {BATCH_SIZE}, {NUM_EPOCHS} epochs) ==="
    );
    let trainer = Trainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_lr(LR);
    trainer.fit(NiN::<AdB>::init(&device), &dataset, &device);
}

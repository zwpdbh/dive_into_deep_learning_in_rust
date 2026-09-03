//! §8.6 Residual Networks (ResNet)
//! https://d2l.ai/chapter_convolutional-modern/resnet.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! Past ~20 layers, adding MORE layers makes plain nets (VGG-style) WORSE —
//! on train loss too, so it's an optimization failure, not overfitting.
//! ResNet's fix is the residual block: learn the residual F(x) − x and add
//! the input back:
//!
//!   y = relu( F(x) + x ),   F = bn(conv) → relu → bn(conv)
//!
//! If the extra layers are useless they can learn F(x) ≈ 0 and the block
//! degrades gracefully to identity — depth can no longer hurt. When F
//! changes the shape (stride 2 or different channels), the shortcut gets a
//! matching 1×1 conv: y = relu(F(x) + W_s·x).
//!
//! A ResNet is then just: stem conv+BN → stages of residual blocks (halve
//! resolution / double channels per stage) → GAP → Linear. Notice it
//! composes every idea from this chapter: 3×3 stacks (VGG), BN after each
//! conv (§8.5), GAP head (NiN §8.3) — which is why, like NiN, the SAME
//! weights accept any input size.
//!
//! Book deviation: the book's stem is conv 7×7 stride 2 + maxpool for 96×96
//! inputs, followed by 4 stages of 2 blocks (ResNet-18). At 28×28 we use a
//! 3×3 stride-1 stem and 3 stages of 2 blocks. The block itself — the whole
//! point of the section — is exactly the book's.
//!
//! Run with: cargo run -p d2l-cli -- ch86

use crate::{AdB, B};
use burn::module::{AutodiffModule, Module};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::norm::{BatchNorm, BatchNormConfig};
use burn::nn::pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig};
use burn::nn::{Initializer, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::activation::relu;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Tensor};
use d2l_common::fashion_mnist as data;
use d2l_common::trainer::{ImageClassifier, Trainer};

// Hyperparameters — the book's values.
const NUM_EPOCHS: usize = 10;
const BATCH_SIZE: usize = 256;
const LR: f64 = 0.05;

/// Python (d2l):
///   class Residual(nn.Module):
///       def __init__(self, num_channels, use_1x1conv=False, strides=1):
///           self.conv1 = nn.LazyConv2d(num_channels, kernel_size=3, padding=1,
///                                      stride=strides)
///           self.conv2 = nn.LazyConv2d(num_channels, kernel_size=3, padding=1)
///           if use_1x1conv:
///               self.conv3 = nn.LazyConv2d(num_channels, kernel_size=1,
///                                          stride=strides)
///           self.bn1 = nn.LazyBatchNorm2d()
///           self.bn2 = nn.LazyBatchNorm2d()
///       def forward(self, X):
///           Y = F.relu(self.bn1(self.conv1(X)))
///           Y = self.bn2(self.conv2(Y))
///           if self.conv3: X = self.conv3(X)
///           Y += X
///           return F.relu(Y)
///
/// `conv3: Option<Conv2d<B>>` is the book's `use_1x1conv` flag made
/// structural: present iff the shortcut must change shape. Burn's Module
/// derive handles Option fields (None = no parameters registered).
#[derive(Module, Debug)]
struct Residual<B: Backend> {
    conv1: Conv2d<B>, // in→out, 3×3, stride s   (the downsampler when s=2)
    bn1: BatchNorm<B>,
    conv2: Conv2d<B>, // out→out, 3×3, stride 1
    bn2: BatchNorm<B>,
    conv3: Option<Conv2d<B>>, // in→out, 1×1, stride s — the shape-matching shortcut
}

impl<B: Backend> Residual<B> {
    fn init(in_channels: usize, out_channels: usize, stride: usize, device: &Device<B>) -> Self {
        let xavier = || Initializer::XavierUniform { gain: 1.0 };
        Self {
            conv1: Conv2dConfig::new([in_channels, out_channels], [3, 3])
                .with_stride([stride, stride])
                .with_padding(PaddingConfig2d::Same)
                .with_initializer(xavier())
                .init(device),
            bn1: BatchNormConfig::new(out_channels).init(device),
            conv2: Conv2dConfig::new([out_channels, out_channels], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .with_initializer(xavier())
                .init(device),
            bn2: BatchNormConfig::new(out_channels).init(device),
            conv3: (in_channels != out_channels || stride != 1).then(|| {
                Conv2dConfig::new([in_channels, out_channels], [1, 1])
                    .with_stride([stride, stride])
                    .with_initializer(xavier())
                    .init(device)
            }),
        }
    }

    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let y = relu(self.bn1.forward(self.conv1.forward(x.clone())));
        let y = self.bn2.forward(self.conv2.forward(y));
        let x = match &self.conv3 {
            Some(conv3) => conv3.forward(x),
            None => x, // identity shortcut — shapes already match
        };
        relu(y + x) // the residual addition
    }
}

/// Stage table: (in, out, stride) per block. Two blocks per stage; the first
/// block of stages 2+ downsamples. (The book's `resnet_block(num_channels,
/// num_residuals, first_block)` factory, flattened.)
const BLOCKS: [(usize, usize, usize); 6] = [
    (16, 16, 1), // stage 1 — like the book's b1: no downsampling
    (16, 16, 1),
    (16, 32, 2), // stage 2 — 28×28 → 14×14
    (32, 32, 1),
    (32, 64, 2), // stage 3 — 14×14 → 7×7
    (64, 64, 1),
];

/// Mini ResNet for 28×28: 3×3 stem + BN → 3 stages × 2 residual blocks →
/// GAP → Linear(64→10). Compare with the book's ResNet-18 stem:
///   nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3),
///   nn.LazyBatchNorm2d(), nn.ReLU(), nn.MaxPool2d(kernel_size=3, stride=2)
/// (a 7×7/s2 stem would throw away most of a 28×28 image).
#[derive(Module, Debug)]
struct MiniResNet<B: Backend> {
    stem: Conv2d<B>,
    stem_bn: BatchNorm<B>,
    blocks: Vec<Residual<B>>,
    gap: AdaptiveAvgPool2d, // the NiN head: (n,64,h,w) → (n,64,1,1)
    fc: Linear<B>,
}

impl<B: Backend> MiniResNet<B> {
    fn init(device: &Device<B>) -> Self {
        let xavier = || Initializer::XavierUniform { gain: 1.0 };
        Self {
            stem: Conv2dConfig::new([1, 16], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .with_initializer(xavier())
                .init(device),
            stem_bn: BatchNormConfig::new(16).init(device),
            blocks: BLOCKS
                .iter()
                .map(|&(cin, cout, stride)| Residual::init(cin, cout, stride, device))
                .collect(),
            gap: AdaptiveAvgPool2dConfig::new([1, 1]).init(),
            fc: LinearConfig::new(64, data::NUM_CLASSES)
                .with_initializer(xavier())
                .init(device),
        }
    }
}

impl<B: Backend> ImageClassifier<B> for MiniResNet<B> {
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        let mut x = relu(self.stem_bn.forward(self.stem.forward(x)));
        for block in &self.blocks {
            x = block.forward(x);
        }
        let x = self.gap.forward(x); // (n,64,1,1)
        let n = x.dims()[0];
        self.fc.forward(x.reshape([n, 64]))
    }
}

/// Shape walkthrough: watch the shortcut's shape-matching — blocks 1–2 keep
/// 28×28, block 3 halves to 14×14 (its conv3 1×1/s2 fires), block 5 to 7×7.
fn shape_walkthrough(device: &Device<AdB>) {
    let model = MiniResNet::<AdB>::init(device);
    let mut x = Tensor::<AdB, 4>::zeros([1, 1, 28, 28], device);
    println!("input          : {:?}", x.dims());
    x = relu(model.stem_bn.forward(model.stem.forward(x)));
    println!("stem 3x3 + bn  : {:?}", x.dims());
    for (i, block) in model.blocks.iter().enumerate() {
        x = block.forward(x);
        let shortcut = if block.conv3.is_some() {
            " (1×1 shortcut)"
        } else {
            ""
        };
        println!("residual {}     : {:?}{}", i + 1, x.dims(), shortcut);
    }
    x = model.gap.forward(x);
    println!("global avgpool : {:?}", x.dims());
    let n = x.dims()[0];
    let x = model.fc.forward(x.reshape([n, 64]));
    println!("fc (logits)    : {:?}", x.dims());
}

pub fn run() {
    let device = Device::<AdB>::default();

    println!("=== §8.6 Mini ResNet: layer-by-layer shapes (28×28 input) ===");
    shape_walkthrough(&device);

    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    println!(
        "\n=== §8.6 Mini ResNet on Fashion-MNIST (SGD lr={LR}, batch {BATCH_SIZE}, {NUM_EPOCHS} epochs) ==="
    );
    let trainer = Trainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_lr(LR);
    let model = trainer.fit(MiniResNet::<AdB>::init(&device), &dataset, &device);

    // Same Burn gotcha as ch85: BatchNorm dispatches train/inference on
    // `ad_enabled`, so per-epoch eval used batch stats. Real eval on the
    // autodiff-off (inner) backend via `valid()`:
    println!("\n=== Final eval after model.valid() (BatchNorm on running stats) ===");
    let model = model.valid();
    let acc = Trainer::accuracy(&model, &dataset.test, &Device::<B>::default());
    println!("test acc (running-stats BN): {acc:.3}");

    println!("\nThis is the architecture family you'll fine-tune in §14.2 for the");
    println!("game-icon classifier: pretrained ResNet, swap the head, train briefly.");
}

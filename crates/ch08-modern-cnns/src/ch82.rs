//! §8.2 Networks Using Blocks (VGG)
//! https://d2l.ai/chapter_convolutional-modern/vgg.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! VGG's contribution is not an architecture but a DESIGN PATTERN: stop
//! wiring individual layers, start repeating a block:
//!
//!   vgg_block = num_convs × (Conv 3×3, padding "same" → ReLU) → MaxPool 2×2/2
//!
//! Why 3×3 stacked: two 3×3 convs see a 5×5 receptive field with FEWER
//! weights (2·9c² vs 25c²) and one more nonlinearity than a single 5×5.
//! Each block halves the resolution; the next block doubles the channels —
//! the skeleton of every modern CNN.
//!
//! THE BURN ANGLE: Burn has no nn.Sequential, but a `Vec<Conv2d<B>>` field
//! inside a Module works fine — the block is a plain struct with a loop in
//! forward. The whole net is then just `blocks: Vec<VggBlock<B>>` + an MLP
//! head: the book's `vgg(conv_arch)` factory function, where conv_arch is a
//! table of (num_convs, out_channels).
//!
//! Book deviation: the book uses 5 blocks on 224×224 inputs; at 28×28 five
//! max-pools would annihilate the image (28→14→7→3→1→0), so we use 3 blocks
//! (28→14→7→3) with the same per-block structure, and a shrunken MLP head
//! (the book's two 4096-unit fc layers would dominate a 28×28 model).
//!
//! Run with: cargo run -p d2l-cli -- ch82
//! (Conv-heavy: training takes minutes on the GPU.)

use crate::AdB;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{Dropout, DropoutConfig, Initializer, Linear, LinearConfig, PaddingConfig2d};
use burn::tensor::activation::relu;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Tensor};
use d2l_common::fashion_mnist as data;
use d2l_common::trainer::{ImageClassifier, Trainer};

// Hyperparameters — the book's values (lr/epochs/batch), Fashion-MNIST at 28×28.
const NUM_EPOCHS: usize = 10;
const BATCH_SIZE: usize = 128;
const LR: f64 = 0.05;

/// The book's `conv_arch` table, scaled to 28×28: (num_convs, out_channels)
/// per block. Book at 224×224: [(1,64), (1,128), (2,256), (2,512), (2,512)].
const CONV_ARCH: [(usize, usize); 3] = [(1, 16), (1, 32), (2, 64)];

/// Python (d2l):
///   def vgg_block(num_convs, out_channels):
///       layers = []
///       for _ in range(num_convs):
///           layers.append(nn.LazyConv2d(out_channels, kernel_size=3, padding=1))
///           layers.append(nn.ReLU())
///       layers.append(nn.LazyMaxPool2d(kernel_size=2, stride=2))
///       return nn.Sequential(*layers)
///
/// `convs: Vec<Conv2d<B>>` IS the Sequential — Burn's Module derive visits
/// Vec elements for parameters, so SGD sees every conv in the loop.
#[derive(Module, Debug)]
struct VggBlock<B: Backend> {
    convs: Vec<Conv2d<B>>,
    pool: MaxPool2d,
}

impl<B: Backend> VggBlock<B> {
    fn init(num_convs: usize, in_channels: usize, out_channels: usize, device: &Device<B>) -> Self {
        let convs = (0..num_convs)
            .map(|i| {
                // First conv maps in→out; the rest map out→out.
                let cin = if i == 0 { in_channels } else { out_channels };
                Conv2dConfig::new([cin, out_channels], [3, 3])
                    .with_padding(PaddingConfig2d::Same) // 3×3 "same" = pad 1
                    .with_initializer(Initializer::XavierUniform { gain: 1.0 }) // book's init_cnn
                    .init(device)
            })
            .collect();
        Self {
            convs,
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
        }
    }

    fn forward(&self, mut x: Tensor<B, 4>) -> Tensor<B, 4> {
        for conv in &self.convs {
            x = relu(conv.forward(x));
        }
        self.pool.forward(x)
    }
}

/// Python (d2l):
///   def vgg(conv_arch):
///       net = nn.Sequential()
///       for (num_convs, out_channels) in conv_arch:
///           net.add(vgg_block(num_convs, out_channels))
///       net.add(nn.Flatten(), nn.LazyLinear(fc), nn.ReLU(), nn.Dropout(0.5),
///               nn.LazyLinear(fc), nn.ReLU(), nn.Dropout(0.5), nn.LazyLinear(10))
///
/// Our head is one fc + dropout + output fc (see module docs for why shrunk).
#[derive(Module, Debug)]
struct Vgg<B: Backend> {
    blocks: Vec<VggBlock<B>>,
    fc1: Linear<B>,
    drop: Dropout,
    fc2: Linear<B>,
}

/// After 3 max-pools: 28×28 → 14×14 → 7×7 → 3×3, with 64 channels.
const FLATTENED: usize = 64 * 3 * 3;

impl<B: Backend> Vgg<B> {
    fn init(device: &Device<B>) -> Self {
        let mut blocks = Vec::new();
        let mut in_channels = 1;
        for &(num_convs, out_channels) in CONV_ARCH.iter() {
            blocks.push(VggBlock::init(num_convs, in_channels, out_channels, device));
            in_channels = out_channels;
        }
        let xavier = Initializer::XavierUniform { gain: 1.0 };
        Self {
            blocks,
            fc1: LinearConfig::new(FLATTENED, 128)
                .with_initializer(xavier.clone())
                .init(device),
            drop: DropoutConfig::new(0.5).init(),
            fc2: LinearConfig::new(128, data::NUM_CLASSES)
                .with_initializer(xavier)
                .init(device),
        }
    }

    /// The book's implicit `self.training` flag as an explicit bool (ch56's
    /// pattern): dropout only on the training path.
    fn classify(&self, x: Tensor<B, 4>, train: bool) -> Tensor<B, 2> {
        let mut h = x;
        for block in &self.blocks {
            h = block.forward(h);
        }
        let n = h.dims()[0];
        let h = h.reshape([n, FLATTENED]); // the book's nn.Flatten()
        let mut h = relu(self.fc1.forward(h));
        if train {
            h = self.drop.forward(h);
        }
        self.fc2.forward(h)
    }
}

impl<B: Backend> ImageClassifier<B> for Vgg<B> {
    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        self.classify(x, false)
    }
    fn forward_train(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        self.classify(x, true)
    }
}

/// The book's shape walkthrough: one dummy image through each VGG block.
fn shape_walkthrough(device: &Device<AdB>) {
    let model = Vgg::<AdB>::init(device);
    let mut x = Tensor::<AdB, 4>::zeros([1, 1, 28, 28], device);
    println!("input         : {:?}", x.dims());
    for (i, block) in model.blocks.iter().enumerate() {
        x = block.forward(x);
        println!("vgg block {}   : {:?}", i + 1, x.dims());
    }
    let n = x.dims()[0];
    let x = x.reshape([n, FLATTENED]);
    println!("flatten       : {:?}", x.dims());
    let x = relu(model.fc1.forward(x));
    println!("fc1+relu      : {:?}", x.dims());
    let x = model.fc2.forward(x);
    println!("fc2 (logits)  : {:?}", x.dims());
}

pub fn run() {
    let device = Device::<AdB>::default();

    println!("=== §8.2 VGG (3 blocks at 28×28): layer-by-layer shapes ===");
    shape_walkthrough(&device);

    let dataset = data::load(&data::data_dir()).expect(
        "data files missing — see the download instructions in d2l-common/src/fashion_mnist.rs",
    );

    println!(
        "\n=== §8.2 VGG on Fashion-MNIST (SGD lr={LR}, batch {BATCH_SIZE}, {NUM_EPOCHS} epochs) ==="
    );
    let trainer = Trainer::new(NUM_EPOCHS)
        .with_batch_size(BATCH_SIZE)
        .with_lr(LR);
    trainer.fit(Vgg::<AdB>::init(&device), &dataset, &device);

    println!("\nNote the book's warning in action: VGG trades params for simplicity —");
    println!("the fc head holds most of the weights. NiN (ch83) removes it entirely.");
}

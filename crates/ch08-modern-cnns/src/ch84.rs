//! §8.4 Multi-Branch Networks (GoogLeNet) — the Inception block only
//! https://d2l.ai/chapter_convolutional-modern/googlenet.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT (and why this file is only the block)
//! ══════════════════════════════════════════════════════════════════════════
//! GoogLeNet itself is historical, but its building block teaches a CONSTRUCT
//! no other ch8 section exercises: PARALLEL BRANCHES + CHANNEL CONCATENATION.
//! That construct recurs where it matters for later work — SSD's multiscale
//! detection heads (§14.7), U-Net skips, feature pyramids — so the block gets
//! a port; the full 9-block network does not.
//!
//! The Inception block: one input, four branches, concatenated along the
//! CHANNEL dim (so spatial size must be preserved in every branch — hence
//! the "same" paddings):
//!
//!   b1: ─────────────────────────────── conv 1×1 ── c1 ch
//!   b2: ──── conv 1×1 (c2.0) ── conv 3×3 (c2.1) ── c2.1 ch
//!   b3: ──── conv 1×1 (c3.0) ── conv 5×5 (c3.1) ── c3.1 ch
//!   b4: ──── maxpool 3×3/s1 ─── conv 1×1 (c4)   ── c4 ch
//!   out = cat([b1, b2, b3, b4], dim=channels)     ── c1+c2.1+c3.1+c4 ch
//!
//! The 1×1 convs do double duty (NiN, §8.3): mix channels, and act as
//! BOTTLENECKS — shrink channels before the expensive 3×3/5×5 convs.
//!
//! Run with: cargo run -p d2l-cli -- ch84

use crate::AdB;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{Initializer, PaddingConfig2d};
use burn::tensor::activation::relu;
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Tensor};

/// Python (d2l):
///   class Inception(nn.Module):
///       def __init__(self, c1, c2, c3, c4):   # c2, c3 are (bottleneck, out) pairs
///           self.b1_1 = nn.LazyConv2d(c1, kernel_size=1)
///           self.b2_1 = nn.LazyConv2d(c2[0], kernel_size=1)
///           self.b2_2 = nn.LazyConv2d(c2[1], kernel_size=3, padding=1)
///           self.b3_1 = nn.LazyConv2d(c3[0], kernel_size=1)
///           self.b3_2 = nn.LazyConv2d(c3[1], kernel_size=5, padding=2)
///           self.b4_1 = nn.LazyMaxPool2d(kernel_size=3, stride=1, padding=1)
///           self.b4_2 = nn.LazyConv2d(c4, kernel_size=1)
///       def forward(self, x):
///           b1 = F.relu(self.b1_1(x))
///           b2 = F.relu(self.b2_2(F.relu(self.b2_1(x))))
///           b3 = F.relu(self.b3_2(F.relu(self.b3_1(x))))
///           b4 = F.relu(self.b4_2(self.b4_1(x)))
///           return torch.cat((b1, b2, b3, b4), dim=1)
///
/// Burn's `Tensor::cat(vec![...], 1)` is `torch.cat(..., dim=1)`.
#[derive(Module, Debug)]
struct Inception<B: Backend> {
    b1_1: Conv2d<B>,
    b2_1: Conv2d<B>, // 1×1 bottleneck
    b2_2: Conv2d<B>, // 3×3
    b3_1: Conv2d<B>, // 1×1 bottleneck
    b3_2: Conv2d<B>, // 5×5
    b4_1: MaxPool2d, // 3×3, stride 1, "same" — note: POOL, then 1×1
    b4_2: Conv2d<B>,
}

impl<B: Backend> Inception<B> {
    /// c2, c3 are (bottleneck_channels, out_channels) — the book's tuples.
    fn init(
        in_channels: usize,
        c1: usize,
        c2: [usize; 2],
        c3: [usize; 2],
        c4: usize,
        device: &Device<B>,
    ) -> Self {
        let conv = |cin: usize, cout: usize, k: usize| {
            Conv2dConfig::new([cin, cout], [k, k])
                .with_padding(PaddingConfig2d::Same) // every branch preserves h×w
                .with_initializer(Initializer::XavierUniform { gain: 1.0 })
                .init(device)
        };
        Self {
            b1_1: conv(in_channels, c1, 1),
            b2_1: conv(in_channels, c2[0], 1),
            b2_2: conv(c2[0], c2[1], 3),
            b3_1: conv(in_channels, c3[0], 1),
            b3_2: conv(c3[0], c3[1], 5), // bottleneck → out
            b4_1: MaxPool2dConfig::new([3, 3])
                .with_strides([1, 1])
                .with_padding(PaddingConfig2d::Same)
                .init(),
            b4_2: conv(in_channels, c4, 1),
        }
    }

    /// The four branches separately — exposed for the walkthrough printout.
    fn branches(&self, x: Tensor<B, 4>) -> [Tensor<B, 4>; 4] {
        let b1 = relu(self.b1_1.forward(x.clone()));
        let b2 = relu(self.b2_2.forward(relu(self.b2_1.forward(x.clone()))));
        let b3 = relu(self.b3_2.forward(relu(self.b3_1.forward(x.clone()))));
        let b4 = relu(self.b4_2.forward(self.b4_1.forward(x)));
        [b1, b2, b3, b4]
    }

    fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let [b1, b2, b3, b4] = self.branches(x);
        Tensor::cat(vec![b1, b2, b3, b4], 1) // ← the construct this file exists for
    }
}

pub fn run() {
    let device = Device::<AdB>::default();

    // The book's example block: 192 input channels, 28×28 maps.
    //   blk = Inception(64, (96, 128), (16, 32), 32)
    //   X = torch.rand(1, 192, 28, 28); blk(X).shape → [1, 256, 28, 28]
    println!("=== §8.4 Inception block: 192 ch in → 64+128+32+32 = 256 ch out ===");
    let blk = Inception::<AdB>::init(192, 64, [96, 128], [16, 32], 32, &device);
    let x = Tensor::<AdB, 4>::zeros([1, 192, 28, 28], &device);
    println!("input          : {:?}", x.dims());

    let [b1, b2, b3, b4] = blk.branches(x.clone());
    println!("branch 1 (1x1)          : {:?}", b1.dims());
    println!("branch 2 (1x1→3x3)      : {:?}", b2.dims());
    println!("branch 3 (1x1→5x5)      : {:?}", b3.dims());
    println!("branch 4 (pool3→1x1)    : {:?}", b4.dims());

    let y = blk.forward(x);
    println!(
        "cat along channels      : {:?}  (spatial size preserved)",
        y.dims()
    );

    // Why the bottlenecks: branch 3's 5×5 conv WITHOUT the 1×1 in front would
    // cost 192·25·32 = 153,600 weights. With it: 192·16 + 16·25·32 = 15,872.
    println!("\nWhy the 1x1 bottlenecks (branch 3's 5x5 conv):");
    println!("  direct    : 192·5·5·32 = {} weights", 192 * 5 * 5 * 32);
    println!(
        "  bottleneck: 192·16 + 16·5·5·32 = {} weights (~{}x cheaper)",
        192 * 16 + 16 * 5 * 5 * 32,
        (192 * 5 * 5 * 32) / (192 * 16 + 16 * 5 * 5 * 32)
    );

    println!("\nFull GoogLeNet = 9 of these blocks stacked (with 1x1 side classifiers);");
    println!("nothing in it is a new construct — skipped. Where THIS pattern returns:");
    println!("SSD's multiscale heads (§14.7), U-Net skips, feature pyramids.");
}

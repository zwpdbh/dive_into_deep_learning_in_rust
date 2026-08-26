//! §4.2 The Image Classification Dataset — Fashion-MNIST loading from scratch.
//!
//! Python (d2l) hides this behind `torchvision.datasets.FashionMNIST`, but
//! under the hood that class does exactly what we do here: download 4 files
//! in the IDX binary format and decode them.
//!
//! IDX is trivially simple (http://yann.lecun.com/exdb/mnist/):
//!   images file: [magic=0x00000803][n_images][n_rows][n_cols][raw u8 pixels]
//!   labels file: [magic=0x00000801][n_labels][raw u8 labels]
//! All 4-byte header fields are BIG-endian. Then it's just raw bytes.
//!
//! Data files (not committed to git — `/data` is in .gitignore):
//!   mkdir -p data/fashion-mnist && cd data/fashion-mnist
//!   BASE=https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion
//!   for f in train-images-idx3-ubyte train-labels-idx1-ubyte \
//!            t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
//!     curl -fsSL -o $f.gz $BASE/$f.gz && gunzip -f $f.gz
//!   done

use burn::backend::NdArray;
use burn::tensor::{Int, Tensor};
use std::path::{Path, PathBuf};

/// The host (CPU) backend the dataset is kept on. Real training pipelines
/// load data on the CPU and move minibatches to the GPU per step — and there
/// is a hard technical reason here: wgpu's buffer-size limit refuses the
/// 188 MB single allocation that 60,000×784 f32 would need on the GPU.
type HostB = NdArray<f32>;

/// The 10 Fashion-MNIST classes, in label order (book §4.2 `text_labels`).
pub const LABEL_NAMES: [&str; 10] = [
    "t-shirt",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "ankle boot",
];

pub const NUM_CLASSES: usize = 10;
/// Image shape as (C, H, W) — one grayscale 28×28 channel. Images keep this
/// shape all the way to the model (like torchvision's FashionMNIST), so
/// chapter 7's CNNs can consume these tensors directly; MLP chapters flatten
/// in `forward` (the book's `X.reshape((-1, num_inputs))` / `nn.Flatten`).
pub const IMAGE_SHAPE: [usize; 3] = [1, 28, 28];
/// Feature count AFTER flattening one image (28×28) — the input width the
/// MLP/softmax chapters give their first layer.
pub const NUM_FEATURES: usize = 28 * 28;

/// One split (train or test) of Fashion-MNIST as HOST tensors.
pub struct Split {
    /// Pixel values scaled to [0, 1] (÷ 255), shape (n, 1, 28, 28).
    /// §4.4 explains why flattening (throwing away spatial structure) is
    /// acceptable for linear models/MLPs — but we keep the spatial shape
    /// HERE and let each model flatten (or not), exactly like the book.
    pub images: Tensor<HostB, 4>,
    /// Class indices 0–9, shape (n,). Int tensor: these are class LABELS,
    /// not regression targets — classification changes the output type.
    pub labels: Tensor<HostB, 1, Int>,
}

/// The full dataset: 60,000 training + 10,000 test images (on the host).
pub struct FashionMnist {
    pub train: Split,
    pub test: Split,
}

/// Default location of the decompressed IDX files (relative to workspace root,
/// which is where `cargo run` executes).
pub fn data_dir() -> PathBuf {
    PathBuf::from("data/fashion-mnist")
}

/// Loads the full dataset from `dir` into HOST (CPU) tensors.
///
/// Note the architecture change vs the naive version: the dataset stays on
/// the CPU; each minibatch is uploaded to the compute backend inside the
/// training loop (see `dataloader::to_backend`). This is what real frameworks
/// do — and it sidesteps wgpu's max-buffer-size limit, which rejects the
/// single 188 MB allocation the full training set would need on the GPU.
pub fn load(dir: &Path) -> std::io::Result<FashionMnist> {
    let device = Default::default();
    Ok(FashionMnist {
        train: Split {
            images: read_images(&dir.join("train-images-idx3-ubyte"), &device)?,
            labels: read_labels(&dir.join("train-labels-idx1-ubyte"), &device)?,
        },
        test: Split {
            images: read_images(&dir.join("t10k-images-idx3-ubyte"), &device)?,
            labels: read_labels(&dir.join("t10k-labels-idx1-ubyte"), &device)?,
        },
    })
}

/// Reads a big-endian u32 from `buf` at byte offset `pos`.
fn read_u32_be(buf: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
}

/// Parses an IDX images file into an (n, 1, 28, 28) host tensor of f32 in [0, 1]
/// — the same (N, C, H, W) shape torchvision yields for Fashion-MNIST.
fn read_images(
    path: &Path,
    device: &burn::tensor::Device<HostB>,
) -> std::io::Result<Tensor<HostB, 4>> {
    let buf = std::fs::read(path)?;
    assert_eq!(read_u32_be(&buf, 0), 0x803, "bad magic in {path:?}"); // 2051 = images
    let n = read_u32_be(&buf, 4) as usize;
    let rows = read_u32_be(&buf, 8) as usize;
    let cols = read_u32_be(&buf, 12) as usize;
    assert_eq!((rows, cols), (28, 28));

    // u8 [0,255] → f32 [0,1]. The book does the same: `X.type(torch.float32) / 255`.
    let pixels: Vec<f32> = buf[16..].iter().map(|&b| b as f32 / 255.0).collect();
    assert_eq!(pixels.len(), n * NUM_FEATURES);
    let [c, h, w] = IMAGE_SHAPE;
    Ok(Tensor::<HostB, 1>::from_floats(pixels.as_slice(), device).reshape([n, c, h, w]))
}

/// Parses an IDX labels file into an (n,) Int host tensor of class indices.
fn read_labels(
    path: &Path,
    device: &burn::tensor::Device<HostB>,
) -> std::io::Result<Tensor<HostB, 1, Int>> {
    let buf = std::fs::read(path)?;
    assert_eq!(read_u32_be(&buf, 0), 0x801, "bad magic in {path:?}"); // 2049 = labels
    let n = read_u32_be(&buf, 4) as usize;

    let labels: Vec<i32> = buf[8..8 + n].iter().map(|&b| b as i32).collect();
    Ok(Tensor::<HostB, 1, Int>::from_ints(
        labels.as_slice(),
        device,
    ))
}

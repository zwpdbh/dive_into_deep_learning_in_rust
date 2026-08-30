//! Generic trainer — the d2l `Trainer` / `trainer.fit(model, data)` pattern
//! for Fashion-MNIST image classification.
//!
//! Python (d2l):
//!   trainer = d2l.Trainer(max_epochs=10)
//!   trainer.fit(model, data)
//!
//! The training/eval loop is written ONCE here; each model only supplies:
//!   * `forward` — images (n, 1, 28, 28) → class scores (n, 10): logits, or
//!                 probabilities for a from-scratch softmax model (ch44) —
//!                 anything argmax-compatible
//!   * `loss`    — defaults to Burn's cross-entropy-on-logits; a from-scratch
//!                 model overrides it with hand-rolled math (ch44's softmax
//!                 CE, ch52's log-sum-exp CE on `MlpScratch`)
//!
//! The trainer owns the rest: shuffled minibatching, the CPU→GPU upload per
//! step, the SGD optimizer, per-epoch loss/accuracy logging, and chunked
//! test-set evaluation.

use burn::module::{AutodiffModule, Module};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Device, ElementConversion, Int, Tensor};

use crate::dataloader;
use crate::fashion_mnist::{FashionMnist, Split};

/// A Burn `Module` that classifies Fashion-MNIST images: (n,1,28,28) → class
/// scores (n,10). This is d2l's `d2l.Classifier` base class: `training_step`
/// there is exactly `loss(forward(X), y)`, shared by every classification
/// model.
pub trait ImageClassifier<B: Backend>: Module<B> {
    /// Inference forward — the model with any train-only behavior (dropout,
    /// §5.6) turned OFF, like PyTorch under `model.eval()`.
    fn forward(&self, images: Tensor<B, 4>) -> Tensor<B, 2>;

    /// Training forward — the book's `if self.training:` branches live here.
    /// Defaults to `forward`; models with dropout (or any train-only
    /// behavior) override this to enable it (see ch56).
    fn forward_train(&self, images: Tensor<B, 4>) -> Tensor<B, 2> {
        self.forward(images)
    }

    /// Scalar batch loss. Defaults to Burn's cross-entropy (fused softmax +
    /// log-sum-exp over LOGITS, like `nn.CrossEntropyLoss`); a from-scratch
    /// model overrides this with its own hand-written version (whose input
    /// may then be probabilities instead — see ch44).
    fn loss(&self, logits: Tensor<B, 2>, targets: Tensor<B, 1, Int>) -> Tensor<B, 1> {
        CrossEntropyLossConfig::new()
            .init(&logits.device())
            .forward(logits, targets)
    }
}

/// Hyperparameters + the fit loop (d2l's `d2l.Trainer`).
pub struct Trainer {
    pub max_epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
}

impl Trainer {
    /// `d2l.Trainer(max_epochs=...)` — the other two fields default to the
    /// book's usual values; override with the `with_*` builders.
    pub fn new(max_epochs: usize) -> Self {
        Self {
            max_epochs,
            batch_size: 256,
            lr: 0.1,
        }
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    pub fn with_lr(mut self, lr: f64) -> Self {
        self.lr = lr;
        self
    }

    /// `trainer.fit(model, data)`: SGD over shuffled minibatches, logging
    /// train loss + test accuracy per epoch. Returns the trained model.
    pub fn fit<B, M>(&self, mut model: M, data: &FashionMnist, device: &Device<B>) -> M
    where
        B: AutodiffBackend,
        M: ImageClassifier<B> + AutodiffModule<B>,
    {
        let mut optim = SgdConfig::new().init::<B, M>();

        for epoch in 0..self.max_epochs {
            let mut loss_sum = 0.0f32;
            let mut n_samples = 0usize;
            for host_batch in dataloader::data_iter(
                data.train.images.clone(),
                data.train.labels.clone(),
                self.batch_size,
            ) {
                // CPU → GPU upload of this minibatch (PyTorch's `.to(device)`).
                let x = dataloader::to_backend(host_batch.x, device);
                let y = dataloader::to_backend_int(host_batch.y, device);

                let bs = y.dims()[0];
                let l = model.loss(model.forward_train(x), y);
                let loss: f32 = l.clone().into_scalar().elem();
                loss_sum += loss * bs as f32;
                n_samples += bs;

                let grads = GradientsParams::from_grads(l.backward(), &model);
                model = optim.step(self.lr, model, grads);
            }
            let acc = Self::accuracy(&model, &data.test, device);
            println!(
                "epoch {}, train loss {:.4}, test acc {:.3}",
                epoch + 1,
                loss_sum / n_samples as f32,
                acc
            );
        }
        model
    }

    /// Chunked split evaluation: the dataset lives on the host, so we upload
    /// one slice at a time (the whole test set as one tensor would be a 31 MB
    /// buffer — fine — but the pattern scales; the 188 MB training set is NOT
    /// fine as a single wgpu buffer, which is why training uploads per-batch).
    pub fn accuracy<B, M>(model: &M, split: &Split, device: &Device<B>) -> f32
    where
        B: Backend,
        M: ImageClassifier<B>,
    {
        let n = split.images.dims()[0];
        let mut correct = 0.0f32;
        for start in (0..n).step_by(1000) {
            let len = 1000.min(n - start);
            let x = dataloader::to_backend(split.images.clone().narrow(0, start, len), device);
            let y = dataloader::to_backend_int(split.labels.clone().narrow(0, start, len), device);
            let logits = model.forward(x);
            let bs = logits.dims()[0] as i32;
            let hits: f32 = logits
                .argmax(1)
                .equal(y.reshape([bs, 1]))
                .float()
                .sum()
                .into_scalar()
                .elem();
            correct += hits;
        }
        correct / n as f32
    }
}

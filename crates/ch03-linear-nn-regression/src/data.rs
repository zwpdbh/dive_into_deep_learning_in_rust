//! §3.3.1 Generating the Dataset — synthetic regression data.
//!
//! Python (d2l):
//!   def synthetic_data(w, b, num_examples):
//!       X = torch.normal(0, 1, (num_examples, len(w)))
//!       y = torch.matmul(X, w) + b
//!       y += torch.normal(0, 0.01, y.shape)
//!       return X, y.reshape((-1, 1))
//!
//! We keep the *true* w and b around: because we know the ground truth,
//! we can later verify that training actually recovered them — this is
//! the whole point of using synthetic data.

use burn::tensor::backend::Backend;
use burn::tensor::{Device, Distribution, Tensor};

/// A synthetic dataset: features `x`, labels `y`, plus the ground truth
/// used to generate them.
pub struct SyntheticRegressionData<B: Backend> {
    /// Features, shape (n_samples, n_features).
    pub x: Tensor<B, 2>,
    /// Labels, shape (n_samples, 1).
    pub y: Tensor<B, 2>,
    /// True weights, shape (n_features, 1). Training should recover this.
    pub true_w: Tensor<B, 2>,
    /// True bias. Training should recover this.
    pub true_b: f32,
}

/// Generates `y = X·w + b + ε` with X ~ N(0, 1) and ε ~ N(0, noise_std²).
pub fn generate<B: Backend>(
    w: &[f32],
    b: f32,
    n_samples: usize,
    noise_std: f32,
    device: &Device<B>,
) -> SyntheticRegressionData<B> {
    let n_features = w.len();

    // Ground-truth weights as a column vector: (n_features, 1)
    let true_w = Tensor::<B, 1>::from_floats(w, device).reshape([n_features, 1]);

    // X ~ N(0, 1), shape (n_samples, n_features)
    let x = Tensor::<B, 2>::random(
        [n_samples, n_features],
        Distribution::Normal(0.0, 1.0),
        device,
    );

    // ε ~ N(0, noise_std²), shape (n_samples, 1)
    let noise = Tensor::<B, 2>::random(
        [n_samples, 1],
        Distribution::Normal(0.0, noise_std as f64),
        device,
    );

    // y = X·w + b + ε
    let y = x.clone().matmul(true_w.clone()) + b + noise;

    SyntheticRegressionData {
        x,
        y,
        true_w,
        true_b: b,
    }
}

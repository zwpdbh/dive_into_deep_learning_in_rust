//! Sanity checks: Int tensor ops + autodiff through cross-entropy + large
//! host→device uploads on Wgpu.

use burn::backend::{Autodiff, Wgpu};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::tensor::{Device, Int, Tensor};

type AdW = Autodiff<Wgpu>;

#[test]
fn int_ops_on_wgpu() {
    let device = Device::<Wgpu>::default();

    let labels = Tensor::<Wgpu, 1, Int>::from_ints([3i32, 1, 2].as_slice(), &device);
    println!("labels: {labels}");

    let x = Tensor::<Wgpu, 2>::from_floats(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
        ],
        &device,
    );

    // gather: expect [[4], [6], [11]]
    let g = x.clone().gather(1, labels.clone().reshape([3, 1]));
    println!("gather (expect 4/6/11): {g}");

    // select rows [2, 0]: expect rows [9..12], [1..4]
    let idx = Tensor::<Wgpu, 1, Int>::from_ints([2i32, 0].as_slice(), &device);
    let s = x.clone().select(0, idx);
    println!("select (expect rows 9..12 then 1..4): {s}");

    // argmax: expect [3, 3, 3]
    let am = x.clone().argmax(1);
    println!("argmax (expect 3,3,3): {am}");

    // equal + float + mean: expect 1/3
    let n = 3i32;
    let acc: f32 = am
        .equal(labels.reshape([n, 1]))
        .float()
        .mean()
        .into_scalar();
    println!("accuracy (expect 0.333): {acc}");
}

#[test]
fn cross_entropy_backward_on_wgpu() {
    let device = Device::<AdW>::default();

    // One sample, 3 classes; true class = 0.
    let logits = Tensor::<AdW, 2>::from_floats([[1.0, 2.0, 3.0]], &device).require_grad();
    let target = Tensor::<AdW, 1, Int>::from_ints([0i32].as_slice(), &device);

    let loss_fn = CrossEntropyLossConfig::new().init(&device);
    let l = loss_fn.forward(logits.clone(), target);
    let lv: f32 = l.clone().into_scalar();
    // CE = -1 + log(e^1 + e^2 + e^3) = -1 + 3.4076 = 2.4076
    println!("loss (expect ~2.4076): {lv}");

    let grads = l.backward();
    let g = logits.grad(&grads).expect("logits require grad");
    // d(CE)/d(logits) = softmax(logits) - one_hot(0)
    //   = [0.0900 - 1, 0.2447, 0.6652] = [-0.9100, 0.2447, 0.6652]
    println!("grad (expect [-0.9100, 0.2447, 0.6652]): {g}");
}

/// Regression test for the wgpu per-buffer-size limit that broke GPU training
/// (see AGENTS.md): a single 60,000×784 f32 tensor (188 MB) cannot be
/// allocated on the GPU, so data must be uploaded in minibatch-sized chunks.
/// This test uploads the full volume in slices and checks the total.
#[test]
fn chunked_upload_on_wgpu() {
    let device = Device::<Wgpu>::default();

    // Same volume as the Fashion-MNIST training images: 60,000 × 784 f32.
    let n = 60_000usize;
    let d = 784usize;
    let chunk = 2_000usize; // rows per upload (≈6 MB — well under the limit)

    let mut uploaded_sum = 0.0f64;
    let mut expected_sum = 0.0f64;
    for start in (0..n).step_by(chunk) {
        let len = chunk.min(n - start);
        // Marker pattern: value = global row index / n.
        let pixels: Vec<f32> = (0..len * d)
            .map(|k| (start + k / d) as f32 / n as f32)
            .collect();
        expected_sum += pixels.iter().map(|&v| v as f64).sum::<f64>();

        let t = Tensor::<Wgpu, 1>::from_floats(pixels.as_slice(), &device).reshape([len, d]);
        let s: f32 = t.sum().into_scalar();
        uploaded_sum += s as f64;
    }

    let rel_err = ((uploaded_sum - expected_sum) / expected_sum).abs();
    println!("uploaded {uploaded_sum:.1}, expected {expected_sum:.1}, rel err {rel_err:.2e}");
    assert!(rel_err < 1e-3, "chunked upload data mismatch");
}

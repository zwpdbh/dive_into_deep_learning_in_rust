//! §5.7 Predicting House Prices on Kaggle
//! https://d2l.ai/chapter_multilayer-perceptrons/kaggle-house-price.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! No new math at all — this section is about REAL DATA. The pipeline is the
//! lesson, and we hand-write everything pandas does in the book:
//!
//!   1. LOAD: train.csv (1460 rows × 81 cols incl. Id + SalePrice),
//!      test.csv (1459 × 80) — downloaded from the public d2l mirror.
//!   2. PREPROCESS (the heart of the section):
//!      * drop `Id` (a row number carries no signal),
//!      * NUMERIC columns: standardize to zero mean / unit variance over the
//!        concatenated train+test rows; NaN → 0 afterwards (= the mean),
//!      * CATEGORICAL columns: one-hot encode over the union of train+test
//!        categories (missing = its own category, the book's dummy_na=True)
//!        → 79 raw columns become ~311 features (330 with the book's pandas
//!        version — modern pandas infers string dtypes differently),
//!      * target: log(SalePrice) — relative errors matter (a 10% miss on a
//!        $100k house ≈ a 10% miss on a $1M house), and the Kaggle metric
//!        (RMSLE) is computed on log prices anyway.
//!   3. MODEL: deliberately trivial — one nn::Linear(331 → 1), MSE loss on
//!      log prices, SGD (lr=0.01, batch=64, 10 epochs — the book's values;
//!      this is literally chapter 3's LinearRegression class).
//!   4. MODEL SELECTION: 5-fold cross-validation to estimate val error.
//!   5. SUBMIT: the book ENSEMBLES the k fold models — average of
//!      exp(predicted log price) — and writes submission.csv.
//!
//! Data (one-time):
//!   cd data/kaggle-house-prices
//!   curl -sSO http://d2l-data.s3-accelerate.amazonaws.com/kaggle_house_pred_train.csv
//!   curl -sSO http://d2l-data.s3-accelerate.amazonaws.com/kaggle_house_pred_test.csv
//!
//! Run with: cargo run -p d2l-cli -- ch57
//!
//! Backend: CPU (NdArray) on purpose, unlike the rest of the chapter. The
//! dataset is tiny (~2 MB — GPU gains nothing), and the on-GPU
//! narrow/cat/select chain produced nondeterministic readback garbage on the
//! Wgpu backend (burn 0.21) — see the note at `AdB` below.

/// Local backend for this section: CPU autodiff (see the header note).
type AdB = burn::backend::Autodiff<burn::backend::NdArray<f32>>;
use burn::module::Module;
use burn::nn::loss::{MseLoss, Reduction};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{Device, Tensor, TensorData};
use d2l_common::dataloader;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

// Hyperparameters — same values as the book.
const NUM_EPOCHS: usize = 10;
const BATCH_SIZE: usize = 64;
const LR: f64 = 0.01; // plain SGD (the book uses d2l.LinearRegression from §3.5)
const K_FOLDS: usize = 5;

// ── Data loading ────────────────────────────────────────────────────────────

fn data_dir() -> PathBuf {
    PathBuf::from("data/kaggle-house-prices")
}

/// (headers, rows) — every cell as a raw string; empty string = missing (NA).
fn load_csv(path: &Path) -> (Vec<String>, Vec<Vec<String>>) {
    let mut rdr = csv::Reader::from_path(path).unwrap_or_else(|_| {
        panic!(
            "{} missing — download it:\n  \
             cd data/kaggle-house-prices && \\\n  \
             curl -sSO http://d2l-data.s3-accelerate.amazonaws.com/{}",
            path.display(),
            path.file_name().unwrap().to_string_lossy()
        )
    });
    let headers = rdr.headers().unwrap().iter().map(String::from).collect();
    let rows = rdr
        .records()
        .map(|r| r.unwrap().iter().map(String::from).collect())
        .collect();
    (headers, rows)
}

// ── §5.7.2 Data Preprocessing — pandas by hand ──────────────────────────────
//
// Python (d2l):
//   all_features = pd.concat((train_data.iloc[:, 1:-1], test_data.iloc[:, 1:]))
//   numeric = all_features.dtypes[all_features.dtypes != 'object'].index
//   all_features[numeric] = all_features[numeric].apply(
//       lambda x: (x - x.mean()) / x.std())
//   all_features[numeric] = all_features[numeric].fillna(0)
//   all_features = pd.get_dummies(all_features, dummy_na=True)
//   y = np.log(train_data.SalePrice)

/// The preprocessed dataset: features for train+test stacked, log-price
/// targets for train, and the test Ids (needed for the submission file).
struct Dataset {
    x_all: Tensor<AdB, 2>,   // (2919, n_features) — train rows on top
    y_train: Tensor<AdB, 2>, // (1460, 1) log prices
    n_train: usize,
    test_ids: Vec<String>,
    n_features: usize,
}

/// Missing cells in this dataset are `"NA"` strings (which pandas' read_csv
/// maps to NaN automatically) — plus genuinely empty cells.
fn is_missing(s: &str) -> bool {
    s.is_empty() || s == "NA"
}

/// A column is NUMERIC if every non-missing cell parses as f64 (that's what
/// pandas' dtype inference amounts to once NA→NaN).
fn is_numeric(rows: &[Vec<String>], col: usize) -> bool {
    rows.iter()
        .all(|r| is_missing(&r[col]) || r[col].parse::<f64>().is_ok())
}

fn preprocess(
    train_headers: &[String],
    train_rows: &[Vec<String>],
    test_headers: &[String],
    test_rows: &[Vec<String>],
    device: &Device<AdB>,
) -> Dataset {
    // Feature columns = train headers minus Id and the SalePrice target.
    // Test columns align by NAME (test.csv simply lacks SalePrice).
    let feat_names: Vec<&str> = train_headers
        .iter()
        .map(String::as_str)
        .filter(|&h| h != "Id" && h != "SalePrice")
        .collect();
    let train_col: Vec<usize> = feat_names
        .iter()
        .map(|h| train_headers.iter().position(|x| x == h).unwrap())
        .collect();
    let test_col: Vec<usize> = feat_names
        .iter()
        .map(|h| test_headers.iter().position(|x| x == h).unwrap())
        .collect();
    let n_train = train_rows.len();

    // Concatenate train+test feature rows (book's pd.concat) so category
    // unions and standardization stats cover both.
    let all_rows: Vec<Vec<String>> = train_rows
        .iter()
        .map(|r| train_col.iter().map(|&c| r[c].clone()).collect())
        .chain(
            test_rows
                .iter()
                .map(|r| test_col.iter().map(|&c| r[c].clone()).collect()),
        )
        .collect();

    // Build the feature matrix column by column.
    let mut columns: Vec<Vec<f32>> = Vec::new(); // one entry per OUTPUT feature
    for j in 0..feat_names.len() {
        if is_numeric(&all_rows, j) {
            // Standardize over non-missing values; missing → 0 (= the mean
            // after standardization). std with ddof=1, like pandas.
            let vals: Vec<f64> = all_rows
                .iter()
                .filter_map(|r| {
                    (!is_missing(&r[j]))
                        .then(|| r[j].parse::<f64>().ok())
                        .flatten()
                })
                .collect();
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                / (vals.len() - 1).max(1) as f64;
            let std = var.sqrt();
            columns.push(
                all_rows
                    .iter()
                    .map(|r| match r[j].parse::<f64>() {
                        Ok(v) if !is_missing(&r[j]) => ((v - mean) / std) as f32,
                        _ => 0.0, // missing → 0 = the (standardized) mean
                    })
                    .collect(),
            );
        } else {
            // One-hot: distinct values over train∪test, missing = "NA" — the
            // book's pd.get_dummies(dummy_na=True). Sorted for determinism.
            let cats: BTreeSet<String> = all_rows
                .iter()
                .map(|r| {
                    if is_missing(&r[j]) {
                        "NA".into()
                    } else {
                        r[j].clone()
                    }
                })
                .collect();
            for cat in &cats {
                columns.push(
                    all_rows
                        .iter()
                        .map(|r| {
                            let v = if is_missing(&r[j]) { "NA" } else { &r[j] };
                            (v == cat) as u8 as f32
                        })
                        .collect(),
                );
            }
        }
    }

    let n_rows = all_rows.len();
    let n_features = columns.len();
    // Row-major flatten: feature f of row r sits at columns[f][r].
    let flat: Vec<f32> = (0..n_rows)
        .flat_map(|r| columns.iter().map(move |c| c[r]))
        .collect();
    let x_all = Tensor::from_data(TensorData::new(flat, [n_rows, n_features]), device);

    // Target: log prices (relative error). SalePrice is the last train column.
    let price_col = train_headers.iter().position(|h| h == "SalePrice").unwrap();
    let y: Vec<f32> = train_rows
        .iter()
        .map(|r| r[price_col].parse::<f32>().unwrap().ln())
        .collect();
    let y_train = Tensor::from_data(TensorData::new(y, [n_train, 1]), device);

    let test_ids = test_rows
        .iter()
        .map(|r| r[test_headers.iter().position(|h| h == "Id").unwrap()].clone())
        .collect();

    Dataset {
        x_all,
        y_train,
        n_train,
        test_ids,
        n_features,
    }
}

// ── §5.7.3/§5.7.4 Training ──────────────────────────────────────────────────
//
// Python (d2l):
//   net = nn.Sequential(nn.LazyLinear(1))          # ONE linear layer
//   loss = nn.MSELoss()                          # on LOG prices
//   optimizer = torch.optim.SGD(net.parameters(), lr=lr)

#[derive(Module, Debug)]
struct LinearRegression<B: Backend> {
    net: Linear<B>,
}

impl<B: Backend> LinearRegression<B> {
    fn init(n_features: usize, device: &Device<B>) -> Self {
        Self {
            net: LinearConfig::new(n_features, 1).init(device),
        }
    }
    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.net.forward(x)
    }
}

/// One full training run on (x, y); returns the trained model.
/// The dataset is tiny (~2 MB), so it lives entirely on the GPU — the
/// Fashion-MNIST host-upload dance is unnecessary here.
fn train(
    x: Tensor<AdB, 2>,
    y: Tensor<AdB, 2>,
    n_features: usize,
    device: &Device<AdB>,
) -> LinearRegression<AdB> {
    let mut model = LinearRegression::<AdB>::init(n_features, device);
    let loss_fn = MseLoss::new();
    let mut optim = SgdConfig::new().init::<AdB, LinearRegression<AdB>>();

    for _epoch in 0..NUM_EPOCHS {
        for batch in dataloader::data_iter(x.clone(), y.clone(), BATCH_SIZE) {
            let l = loss_fn.forward(model.forward(batch.x), batch.y, Reduction::Mean);
            let grads = GradientsParams::from_grads(l.backward(), &model);
            model = optim.step(LR, model, grads);
        }
    }
    model
}

/// Log-MSE: the book's val metric (sqrt of it = the Kaggle RMSLE).
fn log_mse(model: &LinearRegression<AdB>, x: Tensor<AdB, 2>, y: Tensor<AdB, 2>) -> f32 {
    let pred = model.forward(x);
    MseLoss::new()
        .forward(pred, y, Reduction::Mean)
        .into_scalar()
}

// ── §5.7.5 k-Fold Cross-Validation ──────────────────────────────────────────
//
// Python (d2l): train on k−1 folds, validate on the held-out fold, average.
// Folds are plain slices (no shuffle, like the book).

fn k_fold_cross_valid(
    x: &Tensor<AdB, 2>,
    y: &Tensor<AdB, 2>,
    n_features: usize,
    device: &Device<AdB>,
) -> Vec<LinearRegression<AdB>> {
    let n = x.dims()[0];
    let fold = n / K_FOLDS;
    let mut val_sum = 0.0;
    let mut models = Vec::new();

    for i in 0..K_FOLDS {
        // val = fold i; train = everything else. Burn's narrow() rejects
        // zero-length slices, so only glue the non-empty parts (fold 0 has no
        // left part, the last fold has no right part).
        let x_val = x.clone().narrow(0, i * fold, fold);
        let y_val = y.clone().narrow(0, i * fold, fold);
        let mut xs = vec![];
        let mut ys = vec![];
        if i * fold > 0 {
            xs.push(x.clone().narrow(0, 0, i * fold));
            ys.push(y.clone().narrow(0, 0, i * fold));
        }
        if (i + 1) * fold < n {
            xs.push(x.clone().narrow(0, (i + 1) * fold, n - (i + 1) * fold));
            ys.push(y.clone().narrow(0, (i + 1) * fold, n - (i + 1) * fold));
        }
        let x_train = Tensor::cat(xs, 0);
        let y_train = Tensor::cat(ys, 0);

        let model = train(x_train, y_train, n_features, device);
        let va = log_mse(&model, x_val, y_val);
        println!("fold {}, val log mse {:.4}", i + 1, va);
        val_sum += va;
        models.push(model);
    }
    println!(
        "average validation log mse = {:.4}",
        val_sum / K_FOLDS as f32
    );
    models
}

// ── §5.7.6 Submitting Predictions on Kaggle ─────────────────────────────────
//
// Python (d2l):
//   preds = [model(test_features) for model in models]
//   ensemble_preds = torch.exp(torch.cat(preds, 1)).mean(1)
//   submission = pd.DataFrame({'Id': ..., 'SalePrice': ensemble_preds})
//
// The book's submission is an ENSEMBLE: predict log-prices with each of the
// k fold models, exponentiate back to prices, average.
fn write_submission(
    models: &[LinearRegression<AdB>],
    x_test: Tensor<AdB, 2>,
    test_ids: &[String],
    path: &Path,
) {
    let mut price_sum = Tensor::zeros_like(&models[0].forward(x_test.clone()));
    for m in models {
        price_sum = price_sum + m.forward(x_test.clone()).exp();
    }
    let preds: Vec<f32> = (price_sum / models.len() as f32)
        .into_data()
        .to_vec()
        .unwrap();

    let mut wtr = csv::Writer::from_path(path).unwrap();
    wtr.write_record(["Id", "SalePrice"]).unwrap();
    for (id, p) in test_ids.iter().zip(preds) {
        wtr.write_record([id.as_str(), &format!("{p:.1}")]).unwrap();
    }
    println!("submission written to {}", path.display());
}

pub fn run() {
    let device = Device::<AdB>::default();

    println!("=== §5.7 Kaggle house prices: load + preprocess ===");
    let (train_h, train_r) = load_csv(&data_dir().join("kaggle_house_pred_train.csv"));
    let (test_h, test_r) = load_csv(&data_dir().join("kaggle_house_pred_test.csv"));
    let data = preprocess(&train_h, &train_r, &test_h, &test_r, &device);
    println!(
        "features after preprocessing: {} (train {} rows, test {} rows)",
        data.n_features,
        data.n_train,
        data.test_ids.len()
    );

    let n = data.n_train;
    let x_train = data.x_all.clone().narrow(0, 0, n);
    let x_test = data.x_all.clone().narrow(0, n, data.test_ids.len());

    println!("\n=== §5.7.5 {K_FOLDS}-fold cross-validation ===");
    let models = k_fold_cross_valid(&x_train, &data.y_train, data.n_features, &device);

    println!("\n=== §5.7.6 ensemble the {K_FOLDS} fold models, write submission ===");
    write_submission(
        &models,
        x_test,
        &data.test_ids,
        &data_dir().join("submission.csv"),
    );
}

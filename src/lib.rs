//! `RustML` — a from-scratch ML library, a miniature scikit-learn.
//!
//! The goal is learning Rust and ML deeply, so clarity beats cleverness.
//! All linear algebra is implemented ourselves in `src/linalg`; no ndarray,
//! nalgebra, linfa, or smartcore.
//!
//! # Architecture
//!
//! - `error` — `MlError`, the single error type used everywhere.
//! - `traits` — `Estimator`, `Predictor`, `Transformer`.
//!
//! Models take hyperparameters via a builder, keep fitted state in
//! `Option<...>`, and return `Result<T, MlError>` (never `unwrap`/`panic!`
//! in library code).

pub mod data;
pub mod error;
pub mod linalg;
pub mod metrics;
pub mod models;
pub mod optim;
pub mod traits;

pub use error::MlError;
pub use traits::{Estimator, Predictor, Transformer};

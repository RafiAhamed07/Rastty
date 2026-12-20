# Design notes

## Matrix binary ops are named methods

`add`, `sub`, `mul_elementwise`, `matmul`, and `transpose` are inherent
methods on `Matrix`, not impls of `std::ops::{Add, Sub, Mul}`.

This is a deliberate choice for explicitness in ML code (`a.matmul(&b)`
reads clearer than `a * b` for matrices), not because operator traits can't
return `Result`. `std::ops` traits can't return `Result`, and library code
must not panic, so a fallible element-wise op would need a `Result` anyway —
hence named methods returning `Result<Matrix, MlError>`. `transpose` always
succeeds and returns an owned `Matrix`.

## Trait design (Phase 2+)

Three standalone traits, each with concretized `Matrix`/`&[f64]`/`Vec<f64>`
types (no generics until Phase 7):

```rust
pub trait Estimator {   // supervised models
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<(), MlError>;
}

pub trait Predictor {
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>, MlError>;
}

pub trait Transformer { // preprocessors (scalers, encoders)
    fn fit(&mut self, x: &Matrix) -> Result<(), MlError>;
    fn transform(&self, x: &Matrix) -> Result<Matrix, MlError>;
    fn fit_transform(&mut self, x: &Matrix) -> Result<Matrix, MlError> {
        self.fit(x)?;
        self.transform(x)
    }
}
```

- `Estimator` + `Predictor` = supervised models (LinearRegression, etc.).
  `fit` takes `(x, y)`; `predict` returns one `f64` per row as `Vec<f64>`.
- `Transformer` = preprocessors. `fit` takes only `x` (no `y`);
  `transform` returns a `Matrix`; `fit_transform` is a default method
  calling `fit` then `transform`.
- `Transformer` does **not** require `Estimator` or `Predictor`. A preprocessor
  implements only `Transformer`; a supervised model implements only `Estimator`
  + `Predictor`.
- Every public method borrows its inputs (`&self` / `&mut self` / `&Matrix`);
  fitted state lives in `Option<...>`; `predict`/`transform` before `fit`
  returns `MlError::NotFitted`.
- No `unwrap`/`expect`/`panic!` in library code; errors propagate via `Result`.

## Open question: K-Means

K-Means sits between the supervised and preprocessor categories:

- Like `Estimator`/`Predictor`: it learns cluster centers from `X` alone
  (unsupervised, no `y`), then predicts cluster labels per row.
- Like `Transformer`: it could `transform` X into a matrix of per-cluster
  distances or one-hot assignments.

Unresolved: does K-Means implement `Estimator` + `Predictor` (with `predict`
returning cluster indices as `Vec<f64>`), or `Transformer` (with `transform`
returning an assignment/distance matrix), or both? This affects whether a
fitted K-Means can feed into a downstream `Predictor` pipeline. Defer until
a clustering phase; no decision yet.

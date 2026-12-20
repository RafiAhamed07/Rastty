# RustML

A from-scratch ML library in Rust, a miniature scikit-learn. The goal is learning
Rust and ML deeply, so clarity beats cleverness.

## Hard rules
- NO ndarray, nalgebra, linfa, smartcore or similar. Implement `Matrix`/`Vector`
  ourselves in `src/linalg`. Allowed runtime deps: rand, thiserror, serde (optional).
- No `unwrap()`/`expect()`/`panic!` in library code. Return `Result<T, MlError>`.
  Tests and examples may unwrap.
- No `unsafe` unless I explicitly approve it.
- Every public item has a doc comment with a short math note and a doctest example.
- Every algorithm needs unit tests with known values, plus one test against a
  hand-computed or reference result.
- Prefer borrowing (`&Matrix`) over cloning. Explain any `.clone()` in a comment.

## Architecture
- `traits.rs`: `Estimator` (fit), `Predictor` (predict), `Transformer`
  (fit/transform). All models implement these.
- Models take hyperparameters via a builder, e.g. `LinearRegression::new().learning_rate(0.01)`.
- Fitted state lives in the same struct as `Option<...>`. `predict` before `fit`
  returns `MlError::NotFitted`.
- Errors are all in `src/error.rs`, using thiserror.

## Commands
- Build: `cargo build`
- Test: `cargo test --all-features`
- Lint: `cargo clippy --all-targets --all-features -- -D warnings`
- Format: `cargo fmt --all`
- Docs: `cargo doc --no-deps --open`
- Bench: `cargo bench`
- Full check before finishing any task: `/check`

## Workflow
1. Read `docs/ROADMAP.md` and work on the current phase only.
2. Before coding a new module, give a 5-line plan (types, traits, tests) and wait for my OK.
3. Implement in small steps, running `cargo test` after each.
4. Explain Rust concepts used (ownership, traits, generics) briefly in comments
   so I learn from the code.
5. Tick the item in `docs/ROADMAP.md` when done.

## Style
- Idiomatic Rust: iterators over index loops where it doesn't hurt clarity,
  `impl Trait`, `?` for errors.
- f64 everywhere for now (no generic numerics until Phase 7).
- Row-major `Vec<f64>` storage in Matrix.
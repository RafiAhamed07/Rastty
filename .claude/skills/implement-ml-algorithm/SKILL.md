---
name: implement-ml-algorithm
description: Use when adding or modifying an ML algorithm (regression, classification, clustering, tree, optimizer) in RustML. Enforces the trait layout, error handling, tests and docs.
---
# Implementing an ML algorithm in RustML

1. Write the math first: loss/objective, update rule or split criterion, in the doc comment.
2. Struct layout: hyperparameters + `Option<FittedState>`; builder-style setters.
3. Validate inputs in `fit`: non-empty, `x.rows() == y.len()`, finite values,
   else return the right `MlError` variant.
4. Implement `Estimator::fit` and `Predictor::predict`. `predict` before `fit` → `MlError::NotFitted`.
5. Use seeded RNG (`StdRng::seed_from_u64`) for anything random so tests are deterministic.
6. Tests: (a) tiny hand-computed example, (b) shape-mismatch error, (c) not-fitted error,
   (d) convergence on a synthetic dataset (e.g. y = 3x + 2 with small noise).
7. Add `examples/<model>.rs` that loads a dataset from `datasets/` and prints metrics.
8. Run `/check`.
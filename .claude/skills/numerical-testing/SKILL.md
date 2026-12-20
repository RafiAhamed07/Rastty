---
name: numerical-testing
description: Use when writing or debugging tests for floating-point ML code: approximate comparisons, gradient checks, property tests, deterministic seeds.
---
# Numerical testing in RustML

- Never use `==` on floats. Use `approx::assert_relative_eq!(a, b, epsilon = 1e-8)`.
- Gradient check: compare analytic gradient to finite difference
  `(f(x+h) - f(x-h)) / (2h)` with h = 1e-5; relative error should be < 1e-6.
- Use `proptest` for algebraic properties: (A·B)ᵀ = BᵀAᵀ, scaler output has mean≈0, std≈1,
  train/test split sizes always sum to n.
- Test degenerate cases: single row, constant feature, perfectly separable data,
  duplicate points, NaN/inf input.
- Seed every RNG. A flaky test is a bug.
- Compare against known values from a reference (scikit-learn output pasted as a
  constant with a comment saying how it was generated).
//! Optimization routines for fitting model parameters.
//!
//! Math note: an optimizer minimizes a scalar objective `L(w)` over parameters
//! `w` by iterating `w ← w - lr·∇L(w)` until the change in loss falls below a
//! tolerance or an iteration cap is reached.
//!
//! # Examples
//!
//! See [`gradient_descent()`] for a worked example.

pub mod gradient_descent;

pub use gradient_descent::{gradient_descent, GdResult, Solver};

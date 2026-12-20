---
name: autodiff-engine
description: Use when building the reverse-mode automatic differentiation engine and tiny neural network framework (src/autodiff) in RustML.
---
# Autodiff in Rust

Design: tape-based reverse-mode, scalar first, then tensor (Matrix) ops.
- `Tape` owns a `Vec<Node>`; values are lightweight `Var { index, tape: &Tape }` or
  index handles (avoid `Rc<RefCell<>>` graphs at first).
- Each op records inputs + a local-gradient closure or enum op for backward.
- `backward()`: seed grad=1 at the output, walk the tape in reverse, accumulate.
- Verify every op with a finite-difference gradient check (see numerical-testing).
- Order: scalar ops (+, *, exp, ln, tanh) → matmul → sum/mean → ReLU/sigmoid → MSE/CE loss.
- Then build `Linear` layer, `Sequential`, SGD/Adam, and train an MLP on XOR, then iris.
- Compare MLP results to the Logistic Regression baseline.
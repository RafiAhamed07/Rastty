---
description: Scaffold a new ML model end to end
argument-hint: <model name>
---
Add a new model: $ARGUMENTS

Use the `implement-ml-algorithm` skill. Steps:
1. Propose the struct, hyperparameters, and the math in 5 lines. Wait for my OK.
2. Create `src/models/<name>.rs`, register it in `models/mod.rs` and `lib.rs`.
3. Implement `Estimator` and `Predictor`.
4. Add unit tests, a doctest, and `examples/<name>.rs`.
5. Run `/check`, then tick ROADMAP.md.
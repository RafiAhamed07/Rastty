---
name: rust-idioms-review
description: Use when reviewing or refactoring RustML code for idiomatic Rust: ownership, borrowing, iterators, traits, generics, error handling.
---
# Rust idioms checklist

- Accept `&[f64]` / `&Matrix`, not `&Vec<f64>` / `Matrix` by value, unless ownership is needed.
- Use `impl Iterator` / iterator chains (`zip`, `map`, `sum`) instead of manual indexing when equally clear.
- Use `?` and custom `MlError`; implement `From` for conversions; no `unwrap` in `src/`.
- Derive `Debug, Clone, PartialEq` where sensible; implement `Display` for Matrix.
- Prefer enums for closed sets (e.g. `Criterion::{Gini, Entropy}`, `Init::{Random, KMeansPlusPlus}`).
- Keep `pub` surface small; use `pub(crate)` for internals.
- Add `#[must_use]` on builders and pure functions returning values.
- When explaining a change, name the Rust concept (lifetime, move, trait bound) so the user learns.
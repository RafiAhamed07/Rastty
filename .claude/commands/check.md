---
description: Run the full quality gate
---
Run these in order and fix anything that fails, then summarize:
1. `cargo fmt --all -- --check`
2. `cargo clippy --all-targets --all-features -- -D warnings`
3. `cargo test --all-features`
4. `cargo doc --no-deps`
Do not finish until all four pass.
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

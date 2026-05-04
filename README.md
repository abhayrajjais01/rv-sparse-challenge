# RV-Sparse Coding Challenge — Sparse Matrix-Vector Multiply

## Overview

Implementation of `sparse_multiply` — a function that converts a dense row-major
matrix to **Compressed Sparse Row (CSR)** format and performs a sparse
matrix-vector product (**SpMV**), all without any dynamic memory allocation.

## How It Works

The function executes in two phases:

### Phase 1 — CSR Extraction

The dense matrix `A` (stored row-major) is scanned element-by-element.
Each non-zero value is recorded into three caller-provided arrays:

| Array         | Contents                                          |
|---------------|---------------------------------------------------|
| `values`      | Non-zero values, in row-major encounter order      |
| `col_indices` | Column index of each corresponding non-zero value  |
| `row_ptrs`    | `row_ptrs[i]` = offset into `values`/`col_indices` where row `i` begins; `row_ptrs[rows]` = total NNZ |

### Phase 2 — SpMV Computation (`y = A * x`)

For each row `i`, the product is accumulated by iterating **only** over the
non-zero entries stored in the CSR arrays:

```
y[i] = Σ  values[p] * x[col_indices[p]]     for p in [row_ptrs[i], row_ptrs[i+1])
```

This avoids touching zero elements entirely, making the multiply proportional
to the number of non-zeros (`O(nnz)`) rather than the full matrix size (`O(rows × cols)`).

### Zero Dynamic Allocation

The function performs **no** calls to `malloc`, `calloc`, `realloc`, or any
heap allocator. All storage is pre-allocated by the caller and passed in via
pointer arguments.

## Build & Run

```bash
gcc -o run challenge.c -lm
./run
```

> **Note:** `-lm` must appear **after** the source file for the linker to
> resolve `fabs`/`fmax` correctly on some toolchains (e.g., GCC on Linux).

### Expected Output

```
Iter  0 [ ...x..., density=..., nnz=...]: PASS (Max error: 0.00e+00)
...
All tests passed! (100/100 iterations passed)
```

## Repository

This solution is part of the
[rv-sparse](https://github.com/abhayrajjais01/rv-sparse) project —
an open-source RISC-V Vector accelerated sparse linear algebra library
developed under the LFX Mentorship program (Summer 2026).

## Author

Abhay Raj Jaiswal

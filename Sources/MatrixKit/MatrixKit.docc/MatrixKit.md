# ``MatrixKit``

High-throughput single- and double-precision matrix multiplication powered by **SME2**, **SME**, **Apple AMX**, **SVE**, and spill-free **NEON**—in pure Embedded Swift with zero `unsafe`.

## Overview

The size of a ``Matrix`` (`Float`) or ``DoubleMatrix`` (`Double`) is part of its type. A product whose dimensions don't match doesn't compile.

```swift
let looks = Matrix<256, 512> { row, column in Float(row * column) }
let words = Matrix<512, 64>(repeating: 1)
let both = looks * words        // a Matrix<256, 64>
```

``MatrixSpan`` and ``DoubleMatrixSpan`` borrow arbitrary row-major or strided buffers with zero copies (`~Escapable`), and support zero-copy `rows(_:)` slicing for multi-core parallel partitioning.

### Hardware Acceleration

``MatrixAccelerator/active`` automatically selects the fastest hardware engine on the current processor:

| Backend | Hardware | FP32 Tile | FP64 Tile |
|---|---|---:|---:|
| ``MatrixAccelerator/sme2`` | Apple M4 / M5+ (64 B SVL) | 32×32 (2× pipelined `fmopa`) | 32×16 (8× `fmopa .d`) |
| ``MatrixAccelerator/sme`` | ARMv9 SME v1 (64 B SVL) | 32×32 (`fmopa`) | 32×16 (8× `fmopa .d`) |
| ``MatrixAccelerator/amx`` | Apple M1 / M2 / M3 & A13–A17 | 32×32 (2× double-buffered `fma32`) | 32×16 (8-tile `fma64`) |
| ``MatrixAccelerator/sve`` | ARMv9 / Linux SVE | 32×32 (vector-length-agnostic) | 32×16 (vector-length-agnostic) |
| ``MatrixAccelerator/neon`` | All ARM64 / portable fallback | 8×8 (16-acc spill-free NEON) | 8×4 (16-acc spill-free NEON) |

On Apple Silicon clusters where multiple cores share one AMX or SME unit, callers can pass `using: .neon` on sibling cores while driving the matrix unit on one core per cluster for hybrid throughput exceeding either unit alone.

## Topics

### Hardware Discovery

- ``MatrixAccelerator``

### Single Precision (`Float`)

- ``Matrix``
- ``MatrixSpan``

### Double Precision (`Double`)

- ``DoubleMatrix``
- ``DoubleMatrixSpan``

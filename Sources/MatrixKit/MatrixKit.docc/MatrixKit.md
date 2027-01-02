# ``MatrixKit``

Products of large matrices, and equations with them, with the matrix unit of the processor where there is one.

## Overview

The size of a ``Matrix`` is part of its type. A product that doesn't fit doesn't compile, and nobody has to check.

```swift
let looks = Matrix<256, 512, Float> { row, column in Float(row * column) }
let words = Matrix<512, 64, Float>(repeating: 1)
let both = looks * words        // a Matrix<256, 64, Float>
```

``MatrixSpan`` looks at numbers that are elsewhere already, such as a part of a larger matrix. `add(product:_:stride:engine:)` of `MutableSpan` adds a product to numbers in place.

Which way is taken depends on how much there is to do. A few numbers are multiplied directly. More are put in order first, so that they come out of the cache one after another, and are multiplied with NEON, or with the matrix unit on processors that have it. The results are the same for whole numbers, and else differ in their last digits.

### Take a matrix apart

Equations are solved by writing their matrix as a product of simpler ones. Each way to do so is a type, which is made once and then answers many questions.

```swift
let parts = LU(a.span)
if !parts.isSingular {
    var x = b                       // one column, or many side by side
    var all = x.mutableSpan
    parts.solve(&all)               // a · x = b
}
```

| What you have | Take |
|---|---|
| As many equations as unknowns | ``LU`` |
| The same, and the matrix is symmetric and positive, as a covariance is | ``Cholesky``, in half of the time |
| More equations than unknowns | ``QR``, and its `leastSquares` |
| A symmetric matrix, and the question what it does | ``Axes`` |
| Any matrix, and the question how much of it matters | ``Stretching`` |

Where the size is part of the type, `inverse`, `determinant` and `solution(for:)` of ``Matrix`` are all there is to know.

All of them work on halves, and on halves of these. What one half does to the other is a product, and so most of the work is done by the matrix unit.

## Topics

### Equations

- ``LU``
- ``Cholesky``
- ``QR``

### What a matrix does

- ``Axes``
- ``Stretching``

### Matrices

- ``Matrix``
- ``MatrixSpan``
- ``MatrixElement``

### What multiplies

- ``MatrixEngine``

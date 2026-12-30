# ``MatrixKit``

Products of large matrices, with the matrix unit of the processor where there is one.

## Overview

The size of a ``Matrix`` is part of its type. A product that doesn't fit doesn't compile, and nobody has to check.

```swift
let looks = Matrix<256, 512, Float> { row, column in Float(row * column) }
let words = Matrix<512, 64, Float>(repeating: 1)
let both = looks * words        // a Matrix<256, 64, Float>
```

``MatrixSpan`` looks at numbers that are elsewhere already, such as a part of a larger matrix. `add(product:_:stride:engine:)` of `MutableSpan` adds a product to numbers in place.

Which way is taken depends on how much there is to do. A few numbers are multiplied directly. More are put in order first, so that they come out of the cache one after another, and are multiplied with NEON, or with the matrix unit on processors that have it. The results are the same for whole numbers, and else differ in their last digits.

## Topics

### Matrices

- ``Matrix``
- ``MatrixSpan``
- ``MatrixElement``

### What multiplies

- ``MatrixEngine``

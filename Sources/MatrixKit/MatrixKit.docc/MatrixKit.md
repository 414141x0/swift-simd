# ``MatrixKit``

Products of large matrices, and equations with them, with the matrix unit of the processor where there is one.

## Overview

The size of a ``Matrix`` is part of its type. A product that doesn't fit doesn't compile, and nobody has to check.

```swift
let looks = Matrix<256, 512, Float> { row, column in Float(row * column) }
let words = Matrix<512, 64, Float>(repeating: 1)
let both = looks * words        // a Matrix<256, 64, Float>
```

``MatrixSpan`` looks at numbers that are elsewhere already, and a part of one is another one: `a[0..<4, 8..<16]`, or `a[4..., 0...]`. ``MutableMatrixSpan`` is the same for numbers that change. `add(product:_:stride:engine:)` of `MutableSpan` adds a product to numbers in place.

Which way is taken depends on how much there is to do. A few numbers are multiplied directly. More go to the matrix unit, which reads them where they are, or are put in order for NEON if the processor has no such unit. The results are the same for whole numbers, and else differ in their last digits.

### What makes a product quick

All numbers here lie in memory row by row, and the unit reads rows. What it does best is to multiply a row of one matrix by a row of another: each number of the first gives one row of the result. That is the product of the first one *transposed* and the second, so `add(product: a.transposed, b)` has nothing to prepare. For `a · b` the columns of `a` are laid out as rows first, some at a time.

It also reads and writes the cache that several cores share, and not the small one that each of them has. Numbers that a core has just written are on their way for a while. So leave small things to one core, large ones to the unit, and don't let them take turns with the same numbers.

Cores share a unit with their neighbours, and a processor has one for each group of them. Two tasks can make a product nearly twice as fast as one, if each makes some of its rows.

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

Each can be asked to take another matrix of the same size apart, with its `update`. That needs no new memory, so it is the way for a loop.

```swift
var axes = Axes(first.span)
for frame in frames {
    axes.update(frame.span)
    show(axes.values)
}
```

If only the numbers matter, and not the directions, `Axes.values(of:)` and `Stretching.values(of:)` give them sooner.

### How they work

Everything that can be one is a product. ``LU`` and ``Cholesky`` finish some rows, and what these do to all others is one. ``QR`` lets 64 mirrors wait, and applies them together. ``Axes`` and ``Stretching`` first make a matrix with two diagonals that has the same values. Then they halve it, solve both halves, and put them together again: the values of the whole are where a sum of fractions is zero, and its directions are the product of those of the halves and a matrix that can be written down. Values that are alike on both sides drop out on the way, so matrices with many such values take less time.

Numbers that would run over or vanish when they are squared are scaled first. Values are right to about the last digits of the largest one.

## Topics

### Equations

- ``LU``
- ``Cholesky``
- ``QR``

### Equations on many cores

- ``LUStep``
- ``CholeskyStep``

### What a matrix does

- ``Axes``
- ``Stretching``

### Matrices

- ``Matrix``
- ``MatrixSpan``
- ``TransposedMatrixSpan``
- ``MutableMatrixSpan``
- ``MatrixElement``

### What multiplies

- ``MatrixEngine``

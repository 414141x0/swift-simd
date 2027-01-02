# swift-simd

A few vector operations that the standard library doesn't have, or has only slowly. Memory-safe Swift; works in Embedded Swift; no dependencies.

On ARM each of the operations on whole numbers is one instruction. They are the compiler's own NEON functions with names that read like Swift, and with the types of the standard library. On other processors plain Swift does the same.

```swift
import SIMDKit

// The first byte that isn't printable ASCII, 16 at a time.
let i = bytes.firstByte { ($0 .< 0x20) .| ($0 .> 0x7E) }

let sums = SIMD8<Float>(1, 2, 3, 4, 5, 6, 7, 8).runningSums   // 1, 3, 6, 10, 15, 21, 28, 36
let pixel = SIMD4<Float>(0, 0.5, 1, 1).unitBytes              // 0, 128, 255, 255
let light = sums.power(2.4)                                   // eight powers at once

let change = pixels.distance(to: before)                      // |a − b| of 16 bytes
let row = SIMD8<Int16>(clamping: a.products(b))               // whole products, and back to 16 bits without running over
let turned = bytes.lanes(at: order)                           // any order of 16 bytes, from up to 64
let total = SIMD4<Int32>().adding(products: weights, values)  // four sums of four products
```

| | |
|---|---|
| `RawSpan.firstByte(from:where:)` | Search with any test on 16 bytes, including the last few |
| `RawSpan.vector(at:)`, `block(at:)`, `SIMD64.bits(where:)` | 16 or 64 bytes with zeros after the end, and a bit for each that passes a test |
| `OutputSpan.append(_:count:)` | The first few bytes of a vector at once |
| `Base64` | Reading and writing it, both kinds of letters. 6 to 7 GB a second on one core of an M4 Pro |
| `RawSpan.countBytes(from:where:)`, `isAllASCII(from:)` | How many pass a test, and the question that every reader of text begins with |
| `ByteMask.nibbles`, `first`, `bits` | Whether any lane is set, which is the first, and a comparison as 16 bits |
| `deinterleaved()`, `widened`, `pairwiseSums(with:)`, `or(_:mask:)` | Every other lane, twice the width, sums of neighbours, a choice bit by bit |
| `lesser(_:)`, `greater(_:)` | Minimum and maximum without branches |
| `distance(to:)`, `magnitudes`, `mean(with:)` | How far apart, how far from zero, the middle |
| `addingClamped(_:)`, `subtractingClamped(_:)`, `init(clamping:)` | Numbers that stop at the end of their range |
| `products(_:)`, `times(fraction:)`, `adding(products:_:)` | Products twice as wide, products with fractions, and sums of products |
| `shifted(by:)`, `roundedShifted(by:)` | A shift for each lane, to the nearest number if wanted |
| `lanes(at:)` | Tables of 16, 32 or 64 bytes, looked up 16 at a time |
| `min()`, `max()`, `sum()` | Of all lanes, without a loop |
| `whole`, `nearest` | Fractions to whole numbers, without a trap for any of them |
| `together` | Eight bytes or four numbers as a `UInt64`, and back |
| `unitBytes` | 0…1 to 0…255, rounded, without going through each lane's conversion |
| `runningSums` | Prefix sums of eight lanes |
| `log2()`, `exp2()`, `power(_:)`, `cubeRoot()`, `sineAndCosine()`, `angle(y:x:)` | Of eight numbers at once, right to about one part in a million, without a C library |
| `Maths` | The same for a `Double`, right to about its last digits |

## Matrices

`MatrixKit` multiplies large ones, of `Float` or `Double`: with the matrix unit of the processor (SME, from Apple M4 and A18 on) where there is one, and with NEON everywhere else. The size is part of the type, so a product that doesn't fit doesn't compile.

```swift
import MatrixKit

let looks = Matrix<256, 512, Float> { row, column in weights[row][column] }
let both = looks * words                                      // words has 512 rows, or this is an error

// Numbers that are elsewhere already, and sizes that nobody knows before the program runs.
out.add(product: MatrixSpan(a.span, rows: m, columns: k), MatrixSpan(b.span, rows: k, columns: n))
```

One core of an M4 Pro, in billions of operations a second:

| Rows and columns | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|--:|--:|--:|--:|--:|--:|--:|
| `Float` with the matrix unit | | 49 | 116 | 260 | 460 | 710 | 780 |
| `Float` with NEON | 15 | 28 | 59 | 87 | 100 | 105 | 105 |
| `Double` with the matrix unit | | 28 | 52 | 120 | 185 | 210 | 200 |
| `Double` with NEON | 11 | 21 | 33 | 42 | 51 | 54 | 54 |

It also takes matrices apart, which is how equations are solved:

```swift
let x = a.solution(for: b)                                    // a * x == b, or nil if there isn't one solution
let line = QR(points.span).leastSquares(heights)              // what comes closest to too many points
let axes = Axes(covariance.span)                              // eigenvalues and their directions
let flat = Stretching(a.span).rank                            // singular values
```

| | 4 | 32 | 128 | 512 | 1024 |
|---|--:|--:|--:|--:|--:|
| `LU`, and one solution | 0.001 | 0.006 | 0.08 | 1.3 | 5.5 |
| `Cholesky`, for symmetric positive matrices | 0.0003 | 0.003 | 0.05 | 0.7 | 3.0 |
| `QR` | 0.003 | 0.02 | 0.23 | 4.6 | 29 |
| `Axes`, of symmetric matrices | 0.002 | 0.05 | 0.8 | 21 | 140 |
| `Stretching` | 0.003 | 0.09 | 1.5 | 59 | 460 |

Milliseconds for square matrices of `Float` on one core of an M4 Pro. Up to about a hundred rows this is as fast as Apple's Accelerate or faster, and so is solving equations of any size. For the axes and the singular values of large matrices Accelerate takes a third and a fifth of the time.

**Processors before M4 and A18** have a matrix unit too, called AMX. Apple never described it, so MatrixKit leaves it alone unless a program asks for it with the package's trait `AMX`:

```swift
.package(url: "https://github.com/414141x0/swift-simd.git", .upToNextMinor(from: "0.7.0"), traits: ["AMX"])
```

**Why only matrices?** Some cores share one unit. For work on each pixel, such as turning colours into others, it is 1.3 times as fast as NEON on one core, but on all cores together NEON is almost three times as fast. So everything in SIMDKit stays with NEON, and `Parallel` of [swift-parallel](https://github.com/414141x0/swift-parallel) brings in the other cores.

## Add it

```swift
.package(url: "https://github.com/414141x0/swift-simd.git", .upToNextMinor(from: "0.7.0"))
```

and `.product(name: "SIMDKit", package: "swift-simd")` or `.product(name: "MatrixKit", package: "swift-simd")` to the target. Needs Swift 6.4.

## Good to know

In a hot loop the arithmetic is seldom what takes the time. Every `load` from a span is checked, and ten of them side by side cost more than the work between them. Load a wide vector once, and take what you need from it with `lanes(at:)`.

## Licence

MIT, see [LICENSE](LICENSE).

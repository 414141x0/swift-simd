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
| `ByteMask.bits` | A comparison as 16 bits |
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

## Add it

```swift
.package(url: "https://github.com/414141x0/swift-simd.git", from: "0.4.0")
```

and `.product(name: "SIMDKit", package: "swift-simd")` to the target. Needs Swift 6.4.

## Good to know

In a hot loop the arithmetic is seldom what takes the time. Every `load` from a span is checked, and ten of them side by side cost more than the work between them. Load a wide vector once, and take what you need from it with `lanes(at:)`.

## Licence

MIT, see [LICENSE](LICENSE).

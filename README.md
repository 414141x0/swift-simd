# swift-simd

A few vector operations that the standard library doesn't have, or has only slowly. Plain, memory-safe Swift; works in Embedded Swift; no dependencies.

```swift
import SIMDKit

// The first byte that isn't printable ASCII, 16 at a time.
let i = bytes.firstByte { ($0 .< 0x20) .| ($0 .> 0x7E) }

let sums = SIMD8<Float>(1, 2, 3, 4, 5, 6, 7, 8).runningSums   // 1, 3, 6, 10, 15, 21, 28, 36
let pixel = SIMD4<Float>(0, 0.5, 1, 1).unitBytes              // 0, 128, 255, 255
let light = sums.power(2.4)                                   // eight powers at once
```

| | |
|---|---|
| `RawSpan.firstByte(from:where:)` | Search with any test on 16 bytes, including the last few |
| `ByteMask.bits` | A comparison as 16 bits |
| `lesser(_:)`, `greater(_:)` | Minimum and maximum without branches |
| `unitBytes` | 0…1 to 0…255, rounded, without going through each lane's conversion |
| `runningSums` | Prefix sums of eight lanes |
| `log2()`, `exp2()`, `power(_:)`, `cubeRoot()`, `sineAndCosine()`, `angle(y:x:)` | Of eight numbers at once, right to about one part in a million, without a C library |
| `Maths` | The same for a `Double`, right to about its last digits |

## Add it

```swift
.package(url: "https://github.com/414141x0/swift-simd.git", from: "0.3.0")
```

and `.product(name: "SIMDKit", package: "swift-simd")` to the target. Needs Swift 6.4.

## Licence

MIT, see [LICENSE](LICENSE).

# ``SIMDKit``

Minimal, orthogonal vector primitives that the standard library doesn't have, or has only slowly.

## Overview

Every primitive here extends the standard library's own `SIMD` vector types, is `@inlinable @inline(__always)`, and compiles directly to one or two hardware instructions on ARM64 NEON with portable pure-Swift fallbacks elsewhere. Nothing is `unsafe`, and nothing depends on the Swift runtime, so it compiles cleanly in pure Embedded Swift.

```swift
// Scan 64 bytes per iteration with 2-instruction nibble masks (vshrn_n_u16):
let firstNonASCII = bytes.firstByte { $0 .>= 0x80 }
let asciiOnly = bytes.isAllASCII()
let terminators = bytes.countBytes { $0 .< 0x80 }

// Orthogonal deinterleave + widening promotion (vuzp1/vuzp2 + vmovl):
let (even, odd) = chunk.deinterleaved()
let packed16 = (even & 0x7F).widened | (odd.widened &<< 7)
```

On ARM64 each integer primitive maps to a single NEON instruction: saturating arithmetic, widening promotions (`widened`), even/odd deinterleave (`deinterleaved`), bitwise select (`or(_:mask:)`), pairwise sums (`pairwiseSums(with:)`), narrow nibble movemasks (`ByteMask.nibbles`), and 16/32/64-byte table lookups (`lanes(at:)`).

## Topics

### Scanning and Masks

- ``ByteMask``

### Maths

- ``Maths``

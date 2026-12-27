# ``SIMDKit``

Vector operations that the standard library doesn't have, or has only slowly.

## Overview

Everything here is an extension of the standard library's own vector types, is inlined, and compiles to a handful of instructions. Nothing is unsafe, and nothing needs the Swift runtime, so it also works in Embedded Swift.

```swift
// The first byte that isn't printable ASCII, 16 at a time.
let i = bytes.firstByte { ($0 .< 0x20) .| ($0 .> 0x7E) }
```

The test gets 16 bytes and says for each whether it is one to stop at. It must judge each byte by itself, because near the end it also gets bytes that are not part of the search.

## Topics

### Comparing

- ``ByteMask``

### Maths

- ``Maths``

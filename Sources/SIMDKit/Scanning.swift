extension RawSpan {
    /// The first byte from `start` on that passes a test, which looks at 16 at a time.
    ///
    ///     // The first byte that isn't printable ASCII.
    ///     bytes.firstByte { ($0 .< 0x20) .| ($0 .> 0x7E) }
    ///
    /// The test must judge each byte by itself: near the end it also gets bytes that were there before or aren't there at all.
    @inlinable @inline(__always)
    public func firstByte(from start: Int = 0, where test: (SIMD16<UInt8>) -> ByteMask) -> Int? {
        var i = start
        while i &+ 16 <= byteCount {
            let mask = test(load(fromByteOffset: i, as: SIMD16<UInt8>.self))
            if any(mask) { return i &+ mask.bits.trailingZeroBitCount }
            i &+= 16
        }
        if i >= byteCount { return nil }
        // The last ones together with what is before them, if there are 16 in all.
        let first = Swift.max(0, byteCount &- 16)
        var v = SIMD16<UInt8>()
        if byteCount >= 16 { v = load(fromByteOffset: first, as: SIMD16<UInt8>.self) }
        else { for k in 0..<byteCount { v[k] = load(fromByteOffset: k, as: UInt8.self) } }
        let bits = UInt32(test(v).bits) & (1 &<< UInt32(byteCount &- first) &- 1) & ~(1 &<< UInt32(i &- first) &- 1)
        return bits == 0 ? nil : first &+ bits.trailingZeroBitCount
    }
}

extension SIMD16<UInt8> {
    /// Which lanes hold this byte.
    @inlinable @inline(__always)
    public static func .== (a: Self, b: UInt8) -> ByteMask { a .== Self(repeating: b) }
    /// Which lanes hold less than this byte.
    @inlinable @inline(__always)
    public static func .< (a: Self, b: UInt8) -> ByteMask { a .< Self(repeating: b) }
    /// Which lanes hold more than this byte.
    @inlinable @inline(__always)
    public static func .> (a: Self, b: UInt8) -> ByteMask { a .> Self(repeating: b) }
}

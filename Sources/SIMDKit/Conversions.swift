// The standard library converts floating-point vectors to integers lane by lane. Added to 2^23, a small number ends up rounded in the lowest bits.

extension SIMD4<Float> {
    /// Values from 0 to 1 as bytes from 0 to 255, to the nearest.
    @inlinable @inline(__always)
    public var unitBytes: SIMD4<UInt8> {
        let v = self * 255 + 8_388_608
        return SIMD4<UInt8>(UInt8(truncatingIfNeeded: v[0].bitPattern), UInt8(truncatingIfNeeded: v[1].bitPattern),
                            UInt8(truncatingIfNeeded: v[2].bitPattern), UInt8(truncatingIfNeeded: v[3].bitPattern))
    }
}

extension SIMD8<Float> {
    /// Values from 0 to 1 as bytes from 0 to 255, to the nearest.
    @inlinable @inline(__always)
    public var unitBytes: SIMD8<UInt8> {
        let v = self * 255 + 8_388_608
        return SIMD8<UInt8>(UInt8(truncatingIfNeeded: v[0].bitPattern), UInt8(truncatingIfNeeded: v[1].bitPattern),
                            UInt8(truncatingIfNeeded: v[2].bitPattern), UInt8(truncatingIfNeeded: v[3].bitPattern),
                            UInt8(truncatingIfNeeded: v[4].bitPattern), UInt8(truncatingIfNeeded: v[5].bitPattern),
                            UInt8(truncatingIfNeeded: v[6].bitPattern), UInt8(truncatingIfNeeded: v[7].bitPattern))
    }

    /// Each lane with all before it: `[a, a + b, a + b + c, …]`.
    @inlinable @inline(__always)
    public var runningSums: SIMD8<Float> {
        var v = self
        v += SIMD8(0, v[0], v[1], v[2], v[3], v[4], v[5], v[6])
        v += SIMD8(0, 0, v[0], v[1], v[2], v[3], v[4], v[5])
        v += SIMD8(lowHalf: SIMD4(repeating: 0), highHalf: v.lowHalf)
        return v
    }
}

extension SIMD4<UInt32> {
    /// The first lane, the sum of the first two, and so on.
    @inlinable @inline(__always)
    public var runningSums: Self {
        let two = self &+ Self(0, self[0], self[1], self[2])
        return two &+ Self(0, 0, two[0], two[1])
    }
}

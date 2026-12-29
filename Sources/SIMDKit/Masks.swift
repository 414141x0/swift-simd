/// The result of comparing 16 bytes with 16 others.
public typealias ByteMask = SIMDMask<SIMD16<Int8>>

extension SIMDMask where Storage == SIMD16<Int8> {
    /// Four bits per lane (`0x0` or `0xF` in nibble `i`), computed in 2 NEON instructions (`vshrn_n_u16`).
    ///
    /// Use `nibbles.trailingZeroBitCount &>> 2` for the first matching lane index in O(1),
    /// or `nibbles != 0` / `nibbles == .max` to test any/all lanes without horizontal sums.
    @inlinable @inline(__always)
    public var nibbles: UInt64 {
        SIMD16<UInt8>().replacing(with: SIMD16(repeating: 0xFF), where: self).narrowNibbles
    }

    /// A bit for each lane, that of the first lane lowest (single NEON `vpaddq_u8` pairwise chain).
    @inlinable @inline(__always)
    public var bits: UInt16 {
        let v = SIMD16<UInt8>().replacing(with: SIMD16(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128), where: self)
        let p1 = v.pairwiseSums(with: v)
        let p2 = p1.pairwiseSums(with: p1)
        let p3 = p2.pairwiseSums(with: p2)
        return p3.uint16s[0]
    }
}

extension SIMD where Scalar: Comparable {
    /// The lesser of each two lanes, without the branches of `pointwiseMin`.
    @inlinable @inline(__always)
    public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    /// The greater of each two lanes.
    @inlinable @inline(__always)
    public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}

// Where only `Comparable` is known, the standard library compares lane by lane. Where the type is, it takes one instruction.
extension SIMD8<Int8> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD16<Int8> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD32<Int8> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD8<UInt8> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD16<UInt8> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD32<UInt8> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD4<Int16> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD8<Int16> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD16<Int16> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD32<Int16> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD4<UInt16> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD8<UInt16> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD16<UInt16> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD2<Int32> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD4<Int32> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD8<Int32> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD16<Int32> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD2<UInt32> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD4<UInt32> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD8<UInt32> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD16<UInt32> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD2<Float> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD3<Float> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD4<Float> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD8<Float> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD16<Float> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD2<Double> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}
extension SIMD4<Double> {
    @inlinable @inline(__always) public func lesser(_ other: Self) -> Self { replacing(with: other, where: other .< self) }
    @inlinable @inline(__always) public func greater(_ other: Self) -> Self { replacing(with: other, where: other .> self) }
}

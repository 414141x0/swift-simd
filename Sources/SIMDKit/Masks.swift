/// The result of comparing 16 bytes with 16 others.
public typealias ByteMask = SIMDMask<SIMD16<Int8>>

extension SIMDMask where Storage == SIMD16<Int8> {
    /// Four bits for each lane, all of them set or none. Two instructions, so this is the way to ask whether any lane is set, or which is the first.
    @inlinable @inline(__always)
    public var nibbles: UInt64 { SIMD16<UInt8>().replacing(with: SIMD16(repeating: 0xFF), where: self).nibbles }
    /// The first lane that is set, or 16.
    @inlinable @inline(__always)
    public var first: Int { nibbles.trailingZeroBitCount &>> 2 }

    /// A bit for each lane, that of the first lane lowest.
    @inlinable @inline(__always)
    public var bits: UInt16 {
        let v = SIMD16<UInt8>().replacing(with: SIMD16(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128), where: self)
        let two = v.pairwiseSums(with: v), four = two.pairwiseSums(with: two)
        return four.pairwiseSums(with: four).uint16s[0]
    }

    /// A bit for each lane of four masks, that of the first lane of the first one lowest. Little more work than ``bits`` of one.
    @inlinable @inline(__always)
    static func bits(_ a: Self, _ b: Self, _ c: Self, _ d: Self) -> UInt64 {
        let places = SIMD16<UInt8>(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128), none = SIMD16<UInt8>()
        let ab = none.replacing(with: places, where: a).pairwiseSums(with: none.replacing(with: places, where: b))
        let cd = none.replacing(with: places, where: c).pairwiseSums(with: none.replacing(with: places, where: d)), all = ab.pairwiseSums(with: cd)
        return all.pairwiseSums(with: all).lowHalf.together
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

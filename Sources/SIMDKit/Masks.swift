/// The result of comparing 16 bytes with 16 others.
public typealias ByteMask = SIMDMask<SIMD16<Int8>>

extension SIMDMask where Storage == SIMD16<Int8> {
    /// A bit for each lane, that of the first lane lowest.
    @inlinable @inline(__always)
    public var bits: UInt16 {
        let v = SIMD16<UInt8>().replacing(with: SIMD16(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128), where: self)
        return UInt16(truncatingIfNeeded: v.lowHalf.wrappedSum()) | UInt16(truncatingIfNeeded: v.highHalf.wrappedSum()) &<< 8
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

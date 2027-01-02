// What processors can do with whole numbers and the standard library has no word for, or only a slow one. On ARM each of these is one instruction,
// or two for vectors of 32 bytes. Elsewhere `Portable.swift` does the same.

#if arch(arm64) && !PORTABLE
public import _Builtin_intrinsics.arm.neon
#endif

// MARK: - Bytes

extension SIMD16<UInt8> {
    /// How far apart each two are.
    @inlinable @inline(__always) public func distance(to o: Self) -> Self { vabdq_u8(self, o) }
    /// Sums that stop at 255.
    @inlinable @inline(__always) public func addingClamped(_ o: Self) -> Self { vqaddq_u8(self, o) }
    /// Differences that stop at 0.
    @inlinable @inline(__always) public func subtractingClamped(_ o: Self) -> Self { vqsubq_u8(self, o) }
    /// The means of each two, rounded up.
    @inlinable @inline(__always) public func mean(with o: Self) -> Self { vrhaddq_u8(self, o) }
    /// For each index the lane there, or 0 if there is none.
    @inlinable @inline(__always) public func lanes(at i: SIMD16<UInt8>) -> Self { vqtbl1q_u8(self, i) }
    @inlinable @inline(__always) public func min() -> UInt8 { vminvq_u8(self) }
    @inlinable @inline(__always) public func max() -> UInt8 { vmaxvq_u8(self) }
    /// The lanes of these where the bits of a mask are set, and of others where they aren't.
    @inlinable @inline(__always) public func or(_ o: Self, mask: Self) -> Self { vbslq_u8(mask, self, o) }
    /// Every other lane, and those between them.
    @inlinable @inline(__always) public func deinterleaved() -> (even: SIMD8<UInt8>, odd: SIMD8<UInt8>) { (vuzp1_u8(lowHalf, highHalf), vuzp2_u8(lowHalf, highHalf)) }
    /// The same numbers, twice as wide.
    @inlinable @inline(__always) public var widened: SIMD16<UInt16> { SIMD16<UInt16>(lowHalf: vmovl_u8(lowHalf), highHalf: vmovl_high_u8(self)) }
    /// The sums of each two neighbours here, and then of those in the other.
    @inlinable @inline(__always) public func pairwiseSums(with o: Self) -> Self { vpaddq_u8(self, o) }
    /// Two bytes at a time as one number, the first one lowest.
    @inlinable @inline(__always) public var uint16s: SIMD8<UInt16> { vreinterpretq_u16_u8(self) }
    /// Four bits of each lane, if all bits of a lane are the same.
    @inlinable @inline(__always) var nibbles: UInt64 { vmovn_u16(uint16s &>> 4).together }
    /// The sum of all lanes.
    @inlinable @inline(__always) public func sum() -> UInt16 { vaddlvq_u8(self) }
}
extension SIMD32<UInt8> {
    /// For each index the lane there, or 0 if there is none.
    @inlinable @inline(__always) public func lanes(at i: SIMD16<UInt8>) -> SIMD16<UInt8> { vqtbl2q_u8(uint8x16x2_t(val: (lowHalf, highHalf)), i) }
}
extension SIMD64<UInt8> {
    /// For each index the lane there, or 0 if there is none.
    @inlinable @inline(__always) public func lanes(at i: SIMD16<UInt8>) -> SIMD16<UInt8> { vqtbl4q_u8(uint8x16x4_t(val: (lowHalf.lowHalf, lowHalf.highHalf, highHalf.lowHalf, highHalf.highHalf)), i) }
}
extension SIMD8<UInt8> {
    @inlinable @inline(__always) public func distance(to o: Self) -> Self { vabd_u8(self, o) }
    @inlinable @inline(__always) public func addingClamped(_ o: Self) -> Self { vqadd_u8(self, o) }
    @inlinable @inline(__always) public func subtractingClamped(_ o: Self) -> Self { vqsub_u8(self, o) }
    @inlinable @inline(__always) public func mean(with o: Self) -> Self { vrhadd_u8(self, o) }
    /// Whole products, twice as wide.
    @inlinable @inline(__always) public func products(_ o: Self) -> SIMD8<UInt16> { vmull_u8(self, o) }
    /// All lanes as one number, the first one lowest.
    @inlinable @inline(__always) public var together: UInt64 { vreinterpretq_u64_u8(vcombine_u8(self, self))[0] }
    @inlinable @inline(__always) public init(together v: UInt64) { self = vget_low_u8(vreinterpretq_u8_u64(SIMD2(v, 0))) }
    /// The same numbers, twice as wide.
    @inlinable @inline(__always) public var widened: SIMD8<UInt16> { vmovl_u8(self) }
    /// Each number, or the nearest that a byte can be.
    @inlinable @inline(__always) public init(clamping v: SIMD8<Int16>) { self = vqmovun_s16(v) }
    @inlinable @inline(__always) public init(clamping v: SIMD8<UInt16>) { self = vqmovn_u16(v) }
}

// MARK: - 16 bits

extension SIMD8<Int16> {
    /// How far each is from zero.
    @inlinable @inline(__always) public var magnitudes: Self { vabsq_s16(self) }
    /// How far apart each two are.
    @inlinable @inline(__always) public func distance(to o: Self) -> Self { vabdq_s16(self, o) }
    @inlinable @inline(__always) public func addingClamped(_ o: Self) -> Self { vqaddq_s16(self, o) }
    @inlinable @inline(__always) public func subtractingClamped(_ o: Self) -> Self { vqsubq_s16(self, o) }
    /// Each number moved up by so many bits, or down if that is less than zero.
    @inlinable @inline(__always) public func shifted(by n: Self) -> Self { vshlq_s16(self, n) }
    /// The same, to the nearest number.
    @inlinable @inline(__always) public func roundedShifted(by n: Self) -> Self { vrshlq_s16(self, n) }
    /// Products with numbers of which 32768 means 1, to the nearest.
    @inlinable @inline(__always) public func times(fraction o: Self) -> Self { vqrdmulhq_s16(self, o) }
    /// Whole products, twice as wide.
    @inlinable @inline(__always) public func products(_ o: Self) -> SIMD8<Int32> { SIMD8<Int32>(lowHalf: vmull_s16(vget_low_s16(self), vget_low_s16(o)), highHalf: vmull_high_s16(self, o)) }
    @inlinable @inline(__always) public func products(_ o: Int16) -> SIMD8<Int32> { products(Self(repeating: o)) }
    /// Each number, or the nearest that 16 bits can be.
    @inlinable @inline(__always) public init(clamping v: SIMD8<Int32>) { self = vqmovn_high_s32(vqmovn_s32(v.lowHalf), v.highHalf) }
    @inlinable @inline(__always) public func min() -> Int16 { vminvq_s16(self) }
    @inlinable @inline(__always) public func max() -> Int16 { vmaxvq_s16(self) }
    /// The sum of all lanes.
    @inlinable @inline(__always) public func sum() -> Int32 { vaddlvq_s16(self) }
    /// Two bytes at a time.
    @inlinable @inline(__always) public var bytes: SIMD16<UInt8> { vreinterpretq_u8_s16(self) }
    @inlinable @inline(__always) public init(bytes v: SIMD16<UInt8>) { self = vreinterpretq_s16_u8(v) }
}
extension SIMD16<Int16> {
    /// The bytes of eight lanes, of which each index is that of a byte.
    @inlinable @inline(__always) public func lanes(atBytes i: SIMD16<UInt8>) -> SIMD8<Int16> { SIMD8<Int16>(bytes: SIMD32<UInt8>(lowHalf: lowHalf.bytes, highHalf: highHalf.bytes).lanes(at: i)) }
}
extension SIMD8<UInt16> {
    @inlinable @inline(__always) public func distance(to o: Self) -> Self { vabdq_u16(self, o) }
    @inlinable @inline(__always) public func addingClamped(_ o: Self) -> Self { vqaddq_u16(self, o) }
    @inlinable @inline(__always) public func subtractingClamped(_ o: Self) -> Self { vqsubq_u16(self, o) }
    @inlinable @inline(__always) public func shifted(by n: SIMD8<Int16>) -> Self { vshlq_u16(self, n) }
    @inlinable @inline(__always) public func roundedShifted(by n: SIMD8<Int16>) -> Self { vrshlq_u16(self, n) }
    @inlinable @inline(__always) public func products(_ o: Self) -> SIMD8<UInt32> { SIMD8<UInt32>(lowHalf: vmull_u16(vget_low_u16(self), vget_low_u16(o)), highHalf: vmull_high_u16(self, o)) }
    @inlinable @inline(__always) public init(clamping v: SIMD8<UInt32>) { self = vqmovn_high_u32(vqmovn_u32(v.lowHalf), v.highHalf) }
    @inlinable @inline(__always) public init(clamping v: SIMD8<Int32>) { self = vqmovun_high_s32(vqmovun_s32(v.lowHalf), v.highHalf) }
    @inlinable @inline(__always) public func min() -> UInt16 { vminvq_u16(self) }
    @inlinable @inline(__always) public func max() -> UInt16 { vmaxvq_u16(self) }
    @inlinable @inline(__always) public func sum() -> UInt32 { vaddlvq_u16(self) }
    /// The same numbers, twice as wide.
    @inlinable @inline(__always) public var widened: SIMD8<UInt32> { SIMD8<UInt32>(lowHalf: vmovl_u16(vget_low_u16(self)), highHalf: vmovl_high_u16(self)) }
    /// Two bytes for each.
    @inlinable @inline(__always) public var bytes: SIMD16<UInt8> { vreinterpretq_u8_u16(self) }
    /// The lanes of these where the bits of a mask are set, and of others where they aren't.
    @inlinable @inline(__always) public func or(_ o: Self, mask: Self) -> Self { vbslq_u16(mask, self, o) }
}
extension SIMD4<UInt16> {
    /// All lanes as one number, the first one lowest.
    @inlinable @inline(__always) public var together: UInt64 { vreinterpretq_u64_u16(vcombine_u16(self, self))[0] }
    @inlinable @inline(__always) public init(together v: UInt64) { self = vget_low_u16(vreinterpretq_u16_u64(SIMD2(v, 0))) }
    @inlinable @inline(__always) public func shifted(by n: SIMD4<Int16>) -> Self { vshl_u16(self, n) }
    @inlinable @inline(__always) public func or(_ o: Self, mask: Self) -> Self { vbsl_u16(mask, self, o) }
}

// MARK: - 32 bits

extension SIMD4<Int32> {
    @inlinable @inline(__always) public func min() -> Int32 { vminvq_s32(self) }
    @inlinable @inline(__always) public func max() -> Int32 { vmaxvq_s32(self) }
    /// Adds the products of each four bytes to a lane.
    @inlinable @inline(__always) public func adding(products a: SIMD16<Int8>, _ b: SIMD16<Int8>) -> Self {
        #if os(macOS) || targetEnvironment(simulator) || PORTABLE || !arch(arm64)
        vdotq_s32(self, a, b)
        #else
        addingInPairs(a, b)
        #endif
    }
    #if arch(arm64) && !PORTABLE
    /// The same in six steps. All processors that these systems run on have an instruction for it, but for an iPhone the compiler counts on less than that.
    @usableFromInline @inline(__always) func addingInPairs(_ a: SIMD16<Int8>, _ b: SIMD16<Int8>) -> Self {
        vaddq_s32(self, vpaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b))), vpaddlq_s16(vmull_high_s8(a, b))))
    }
    #endif
}
extension SIMD4<UInt32> {
    /// Adds the products of each four bytes to a lane.
    @inlinable @inline(__always) public func adding(products a: SIMD16<UInt8>, _ b: SIMD16<UInt8>) -> Self {
        #if os(macOS) || targetEnvironment(simulator) || PORTABLE || !arch(arm64)
        vdotq_u32(self, a, b)
        #else
        addingInPairs(a, b)
        #endif
    }
    #if arch(arm64) && !PORTABLE
    @usableFromInline @inline(__always) func addingInPairs(_ a: SIMD16<UInt8>, _ b: SIMD16<UInt8>) -> Self {
        vaddq_u32(self, vpaddq_u32(vpaddlq_u16(vmull_u8(vget_low_u8(a), vget_low_u8(b))), vpaddlq_u16(vmull_high_u8(a, b))))
    }
    #endif
}
extension SIMD8<Int32> {
    @inlinable @inline(__always) public var magnitudes: Self { Self(lowHalf: vabsq_s32(lowHalf), highHalf: vabsq_s32(highHalf)) }
    @inlinable @inline(__always) public func min() -> Int32 { vminvq_s32(vminq_s32(lowHalf, highHalf)) }
    @inlinable @inline(__always) public func max() -> Int32 { vmaxvq_s32(vmaxq_s32(lowHalf, highHalf)) }
    /// Each moved up by so many bits, or down if that is less than zero, to the nearest number.
    @inlinable @inline(__always) public func roundedShifted(by n: Int32) -> Self { let n = SIMD4<Int32>(repeating: n); return Self(lowHalf: vrshlq_s32(lowHalf, n), highHalf: vrshlq_s32(highHalf, n)) }
}

// MARK: - Fractions

extension SIMD4<Float> {
    /// Whole numbers, without what follows the point. What 32 bits can't be becomes the nearest that they can, and what isn't a number becomes 0.
    @inlinable @inline(__always) public var whole: SIMD4<Int32> { vcvtq_s32_f32(self) }
    /// The nearest whole numbers.
    @inlinable @inline(__always) public var nearest: SIMD4<Int32> { vcvtnq_s32_f32(self) }
    @inlinable @inline(__always) public func sum() -> Float { let v = lowHalf + highHalf; return v[0] + v[1] }
    @inlinable @inline(__always) public func min() -> Float { vminnmvq_f32(self) }
    @inlinable @inline(__always) public func max() -> Float { vmaxnmvq_f32(self) }
}
extension SIMD8<Float> {
    @inlinable @inline(__always) public var whole: SIMD8<Int32> { SIMD8<Int32>(lowHalf: lowHalf.whole, highHalf: highHalf.whole) }
    @inlinable @inline(__always) public var nearest: SIMD8<Int32> { SIMD8<Int32>(lowHalf: lowHalf.nearest, highHalf: highHalf.nearest) }
}

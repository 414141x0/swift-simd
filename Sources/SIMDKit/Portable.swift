// The instructions that `Integers.swift` uses, by the names that ARM gave them, for processors that don't have them. Lane by lane; compilers find their own way from there.

#if !arch(arm64) || PORTABLE

@usableFromInline typealias B8 = SIMD8<UInt8>
@usableFromInline typealias B16 = SIMD16<UInt8>
@usableFromInline typealias H4 = SIMD4<UInt16>
@usableFromInline typealias H8 = SIMD8<UInt16>
@usableFromInline typealias S4 = SIMD4<Int16>
@usableFromInline typealias S8 = SIMD8<Int16>
@usableFromInline typealias I4 = SIMD4<Int32>
@usableFromInline typealias U4 = SIMD4<UInt32>
@usableFromInline typealias F4 = SIMD4<Float>

/// What one lane becomes, from those of one or two others.
@inlinable @inline(__always) func each<A: SIMD, R: SIMD>(_ a: A, _ f: (A.Scalar) -> R.Scalar) -> R { var r = R(); for i in 0..<r.scalarCount { r[i] = f(a[i]) }; return r }
@inlinable @inline(__always) func each<A: SIMD, B: SIMD, R: SIMD>(_ a: A, _ b: B, from: Int = 0, _ f: (A.Scalar, B.Scalar) -> R.Scalar) -> R { var r = R(); for i in 0..<r.scalarCount { r[i] = f(a[from + i], b[from + i]) }; return r }
@inlinable @inline(__always) func reduce<A: SIMD, R>(_ a: A, _ start: R, _ f: (R, A.Scalar) -> R) -> R { var r = start; for i in 0..<a.scalarCount { r = f(r, a[i]) }; return r }
@inlinable @inline(__always) func distance<T: FixedWidthInteger>(_ a: T, _ b: T) -> T { a > b ? a &- b : b &- a }
@inlinable @inline(__always) func plus<T: FixedWidthInteger>(_ a: T, _ b: T) -> T { let (v, o) = a.addingReportingOverflow(b); return !o ? v : b < 0 ? .min : .max }
@inlinable @inline(__always) func minus<T: FixedWidthInteger>(_ a: T, _ b: T) -> T { let (v, o) = a.subtractingReportingOverflow(b); return !o ? v : b < 0 ? .max : .min }
/// Moves up, or down, to the nearest number if `rounds`.
@inlinable @inline(__always) func move<T: FixedWidthInteger>(_ a: T, _ n: Int, rounds: Bool = false) -> T { T(truncatingIfNeeded: (rounds && n < 0 && n > -64 ? Int64(a) + 1 << Int64(-n - 1) : Int64(a)) << Int64(n)) }

@inlinable func vabd_u8(_ a: B8, _ b: B8) -> B8 { each(a, b, distance) }
@inlinable func vabdq_u8(_ a: B16, _ b: B16) -> B16 { each(a, b, distance) }
@inlinable func vabdq_u16(_ a: H8, _ b: H8) -> H8 { each(a, b, distance) }
@inlinable func vabdq_s16(_ a: S8, _ b: S8) -> S8 { each(a, b, distance) }
@inlinable func vabsq_s16(_ a: S8) -> S8 { each(a) { $0 < 0 ? 0 &- $0 : $0 } }
@inlinable func vabsq_s32(_ a: I4) -> I4 { each(a) { $0 < 0 ? 0 &- $0 : $0 } }
@inlinable func vqadd_u8(_ a: B8, _ b: B8) -> B8 { each(a, b, plus) }
@inlinable func vqaddq_u8(_ a: B16, _ b: B16) -> B16 { each(a, b, plus) }
@inlinable func vqaddq_u16(_ a: H8, _ b: H8) -> H8 { each(a, b, plus) }
@inlinable func vqaddq_s16(_ a: S8, _ b: S8) -> S8 { each(a, b, plus) }
@inlinable func vqsub_u8(_ a: B8, _ b: B8) -> B8 { each(a, b, minus) }
@inlinable func vqsubq_u8(_ a: B16, _ b: B16) -> B16 { each(a, b, minus) }
@inlinable func vqsubq_u16(_ a: H8, _ b: H8) -> H8 { each(a, b, minus) }
@inlinable func vqsubq_s16(_ a: S8, _ b: S8) -> S8 { each(a, b, minus) }
@inlinable func vrhadd_u8(_ a: B8, _ b: B8) -> B8 { each(a, b) { ($0 | $1) &- ($0 ^ $1) >> 1 } }
@inlinable func vrhaddq_u8(_ a: B16, _ b: B16) -> B16 { each(a, b) { ($0 | $1) &- ($0 ^ $1) >> 1 } }

@inlinable func vaddlvq_u8(_ a: B16) -> UInt16 { reduce(a, 0) { $0 + UInt16($1) } }
@inlinable func vaddlvq_u16(_ a: H8) -> UInt32 { reduce(a, 0) { $0 + UInt32($1) } }
@inlinable func vaddlvq_s16(_ a: S8) -> Int32 { reduce(a, 0) { $0 + Int32($1) } }
@inlinable func vminvq_u8(_ a: B16) -> UInt8 { reduce(a, .max, min) }
@inlinable func vmaxvq_u8(_ a: B16) -> UInt8 { reduce(a, .min, max) }
@inlinable func vminvq_u16(_ a: H8) -> UInt16 { reduce(a, .max, min) }
@inlinable func vmaxvq_u16(_ a: H8) -> UInt16 { reduce(a, .min, max) }
@inlinable func vminvq_s16(_ a: S8) -> Int16 { reduce(a, .max, min) }
@inlinable func vmaxvq_s16(_ a: S8) -> Int16 { reduce(a, .min, max) }
@inlinable func vminvq_s32(_ a: I4) -> Int32 { reduce(a, .max, min) }
@inlinable func vmaxvq_s32(_ a: I4) -> Int32 { reduce(a, .min, max) }
@inlinable func vminnmvq_f32(_ a: F4) -> Float { reduce(a, .nan, Float.minimum) }
@inlinable func vmaxnmvq_f32(_ a: F4) -> Float { reduce(a, .nan, Float.maximum) }
@inlinable func vminq_s32(_ a: I4, _ b: I4) -> I4 { each(a, b, min) }
@inlinable func vmaxq_s32(_ a: I4, _ b: I4) -> I4 { each(a, b, max) }

@inlinable func vmull_u8(_ a: B8, _ b: B8) -> H8 { each(a, b) { UInt16($0) &* UInt16($1) } }
@inlinable func vmull_u16(_ a: H4, _ b: H4) -> U4 { each(a, b) { UInt32($0) &* UInt32($1) } }
@inlinable func vmull_s16(_ a: S4, _ b: S4) -> I4 { each(a, b) { Int32($0) &* Int32($1) } }
@inlinable func vmull_high_u16(_ a: H8, _ b: H8) -> U4 { each(a, b, from: 4) { UInt32($0) &* UInt32($1) } }
@inlinable func vmull_high_s16(_ a: S8, _ b: S8) -> I4 { each(a, b, from: 4) { Int32($0) &* Int32($1) } }
@inlinable func vqrdmulhq_s16(_ a: S8, _ b: S8) -> S8 { each(a, b) { Int16(clamping: (Int32($0) &* Int32($1) &+ 1 << 14) >> 15) } }
@inlinable func vdotq_s32(_ s: I4, _ a: SIMD16<Int8>, _ b: SIMD16<Int8>) -> I4 { var r = s; for i in 0..<16 { r[i / 4] &+= Int32(a[i]) &* Int32(b[i]) }; return r }
@inlinable func vdotq_u32(_ s: U4, _ a: B16, _ b: B16) -> U4 { var r = s; for i in 0..<16 { r[i / 4] &+= UInt32(a[i]) &* UInt32(b[i]) }; return r }

@inlinable func vshl_u16(_ a: H4, _ n: S4) -> H4 { each(a, n) { move($0, Int(Int8(truncatingIfNeeded: $1))) } }
@inlinable func vshlq_u16(_ a: H8, _ n: S8) -> H8 { each(a, n) { move($0, Int(Int8(truncatingIfNeeded: $1))) } }
@inlinable func vshlq_s16(_ a: S8, _ n: S8) -> S8 { each(a, n) { move($0, Int(Int8(truncatingIfNeeded: $1))) } }
@inlinable func vrshlq_u16(_ a: H8, _ n: S8) -> H8 { each(a, n) { move($0, Int(Int8(truncatingIfNeeded: $1)), rounds: true) } }
@inlinable func vrshlq_s16(_ a: S8, _ n: S8) -> S8 { each(a, n) { move($0, Int(Int8(truncatingIfNeeded: $1)), rounds: true) } }
@inlinable func vrshlq_s32(_ a: I4, _ n: I4) -> I4 { each(a, n) { move($0, Int(Int8(truncatingIfNeeded: $1)), rounds: true) } }

@inlinable func vqmovun_s16(_ a: S8) -> B8 { each(a) { UInt8(clamping: $0) } }
@inlinable func vqmovn_u16(_ a: H8) -> B8 { each(a) { UInt8(clamping: $0) } }
@inlinable func vqmovn_s32(_ a: I4) -> S4 { each(a) { Int16(clamping: $0) } }
@inlinable func vqmovn_u32(_ a: U4) -> H4 { each(a) { UInt16(clamping: $0) } }
@inlinable func vqmovun_s32(_ a: I4) -> H4 { each(a) { UInt16(clamping: $0) } }
@inlinable func vqmovn_high_s32(_ a: S4, _ b: I4) -> S8 { S8(lowHalf: a, highHalf: vqmovn_s32(b)) }
@inlinable func vqmovn_high_u32(_ a: H4, _ b: U4) -> H8 { H8(lowHalf: a, highHalf: vqmovn_u32(b)) }
@inlinable func vqmovun_high_s32(_ a: H4, _ b: I4) -> H8 { H8(lowHalf: a, highHalf: vqmovun_s32(b)) }
@inlinable func vcvtq_s32_f32(_ a: F4) -> I4 { each(a) { $0.isNaN ? 0 : $0 >= 2_147_483_648 ? .max : $0 < -2_147_483_648 ? .min : Int32($0) } }
@inlinable func vcvtnq_s32_f32(_ a: F4) -> I4 { vcvtq_s32_f32(a.rounded(.toNearestOrEven)) }

@inlinable func vget_low_u8(_ a: B16) -> B8 { a.lowHalf }
@inlinable func vget_low_u16(_ a: H8) -> H4 { a.lowHalf }
@inlinable func vget_low_s16(_ a: S8) -> S4 { a.lowHalf }
@inlinable func vcombine_u8(_ a: B8, _ b: B8) -> B16 { B16(lowHalf: a, highHalf: b) }
@inlinable func vcombine_u16(_ a: H4, _ b: H4) -> H8 { H8(lowHalf: a, highHalf: b) }
@inlinable func vbsl_u16(_ m: H4, _ a: H4, _ b: H4) -> H4 { a & m | b & ~m }
@inlinable func vbslq_u16(_ m: H8, _ a: H8, _ b: H8) -> H8 { a & m | b & ~m }
@inlinable func vbslq_u8(_ m: B16, _ a: B16, _ b: B16) -> B16 { a & m | b & ~m }
@inlinable func vuzp1_u8(_ a: B8, _ b: B8) -> B8 { B8(a[0], a[2], a[4], a[6], b[0], b[2], b[4], b[6]) }
@inlinable func vuzp2_u8(_ a: B8, _ b: B8) -> B8 { B8(a[1], a[3], a[5], a[7], b[1], b[3], b[5], b[7]) }
@inlinable func vmovl_u8(_ a: B8) -> H8 { each(a) { UInt16($0) } }
@inlinable func vmovl_high_u8(_ a: B16) -> H8 { each(a.highHalf) { UInt16($0) } }
@inlinable func vmovl_u16(_ a: H4) -> U4 { each(a) { UInt32($0) } }
@inlinable func vmovl_high_u16(_ a: H8) -> U4 { each(a.highHalf) { UInt32($0) } }
@inlinable func vpaddq_u8(_ a: B16, _ b: B16) -> B16 {
    var r = B16()
    for i in 0..<8 { r[i] = a[2 * i] &+ a[2 * i + 1] }
    for i in 0..<8 { r[8 + i] = b[2 * i] &+ b[2 * i + 1] }
    return r
}
@inlinable func vmovn_u16(_ a: H8) -> B8 { each(a) { UInt8(truncatingIfNeeded: $0) } }
@inlinable func vreinterpretq_u16_u8(_ a: B16) -> H8 { var r = H8(); for i in 0..<8 { r[i] = UInt16(a[2 * i]) | UInt16(a[2 * i + 1]) &<< 8 }; return r }
@inlinable func vreinterpretq_u8_u16(_ a: H8) -> B16 { var r = B16(); for i in 0..<16 { r[i] = UInt8(truncatingIfNeeded: a[i / 2] &>> UInt16(i % 2 * 8)) }; return r }

@inlinable func vreinterpretq_u8_s16(_ a: S8) -> B16 { var r = B16(); for i in 0..<16 { r[i] = UInt8(truncatingIfNeeded: a[i / 2] >> Int16(i % 2 * 8)) }; return r }
@inlinable func vreinterpretq_s16_u8(_ a: B16) -> S8 { var r = S8(); for i in 0..<8 { r[i] = Int16(truncatingIfNeeded: UInt16(a[2 * i]) | UInt16(a[2 * i + 1]) << 8) }; return r }
@inlinable func vreinterpretq_u64_u8(_ a: B16) -> SIMD2<UInt64> { var r = SIMD2<UInt64>(); for i in 0..<16 { r[i / 8] |= UInt64(a[i]) << UInt64(i % 8 * 8) }; return r }
@inlinable func vreinterpretq_u8_u64(_ a: SIMD2<UInt64>) -> B16 { var r = B16(); for i in 0..<16 { r[i] = UInt8(truncatingIfNeeded: a[i / 8] >> UInt64(i % 8 * 8)) }; return r }
@inlinable func vreinterpretq_u64_u16(_ a: H8) -> SIMD2<UInt64> { var r = SIMD2<UInt64>(); for i in 0..<8 { r[i / 4] |= UInt64(a[i]) << UInt64(i % 4 * 16) }; return r }
@inlinable func vreinterpretq_u16_u64(_ a: SIMD2<UInt64>) -> H8 { var r = H8(); for i in 0..<8 { r[i] = UInt16(truncatingIfNeeded: a[i / 4] >> UInt64(i % 4 * 16)) }; return r }

@usableFromInline struct uint8x16x2_t { @usableFromInline var val: (B16, B16); @inlinable init(val: (B16, B16)) { self.val = val } }
@usableFromInline struct uint8x16x4_t { @usableFromInline var val: (B16, B16, B16, B16); @inlinable init(val: (B16, B16, B16, B16)) { self.val = val } }
@inlinable func vqtbl1q_u8(_ t: B16, _ i: B16) -> B16 { each(i) { $0 < 16 ? t[Int($0)] : 0 } }
@inlinable func vqtbl2q_u8(_ t: uint8x16x2_t, _ i: B16) -> B16 { each(i) { $0 < 16 ? t.val.0[Int($0)] : $0 < 32 ? t.val.1[Int($0) - 16] : 0 } }
@inlinable func vqtbl4q_u8(_ t: uint8x16x4_t, _ i: B16) -> B16 {
    let a = SIMD64<UInt8>(lowHalf: SIMD32(lowHalf: t.val.0, highHalf: t.val.1), highHalf: SIMD32(lowHalf: t.val.2, highHalf: t.val.3))
    return each(i) { $0 < 64 ? a[Int($0)] : 0 }
}

#endif

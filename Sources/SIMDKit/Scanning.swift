// Scanning.swift — Cache-line-unrolled (64-byte) SIMD byte scanning, counting, and ASCII checks.

extension RawSpan {
    /// The first byte from `start` on that passes a test, scanning 64 bytes (4 NEON vectors) per loop
    /// and using 2-instruction `ByteMask.nibbles` (`vshrn_n_u16`) to pinpoint the exact lane.
    ///
    ///     // The first byte that isn't printable ASCII.
    ///     bytes.firstByte { ($0 .< 0x20) .| ($0 .> 0x7E) }
    @inlinable @inline(__always)
    public func firstByte(from start: Int = 0, where test: (SIMD16<UInt8>) -> ByteMask) -> Int? {
        var i = start
        // 64-byte cache-line unrolled fast path (1 branch per 64 bytes!)
        while i &+ 64 <= byteCount {
            let m0 = test(load(fromByteOffset: i, as: SIMD16<UInt8>.self))
            let m1 = test(load(fromByteOffset: i &+ 16, as: SIMD16<UInt8>.self))
            let m2 = test(load(fromByteOffset: i &+ 32, as: SIMD16<UInt8>.self))
            let m3 = test(load(fromByteOffset: i &+ 48, as: SIMD16<UInt8>.self))
            let combined = (m0 .| m1) .| (m2 .| m3)
            if combined.nibbles != 0 {
                let n0 = m0.nibbles; if n0 != 0 { return i &+ (n0.trailingZeroBitCount &>> 2) }
                let n1 = m1.nibbles; if n1 != 0 { return i &+ 16 &+ (n1.trailingZeroBitCount &>> 2) }
                let n2 = m2.nibbles; if n2 != 0 { return i &+ 32 &+ (n2.trailingZeroBitCount &>> 2) }
                return i &+ 48 &+ (m3.nibbles.trailingZeroBitCount &>> 2)
            }
            i &+= 64
        }
        while i &+ 16 <= byteCount {
            let n = test(load(fromByteOffset: i, as: SIMD16<UInt8>.self)).nibbles
            if n != 0 { return i &+ (n.trailingZeroBitCount &>> 2) }
            i &+= 16
        }
        if i >= byteCount { return nil }
        let first = Swift.max(0, byteCount &- 16)
        var v = SIMD16<UInt8>()
        if byteCount >= 16 { v = load(fromByteOffset: first, as: SIMD16<UInt8>.self) }
        else { for k in 0..<byteCount { v[k] = load(fromByteOffset: k, as: UInt8.self) } }
        let bits = UInt32(test(v).bits) & (1 &<< UInt32(byteCount &- first) &- 1) & ~(1 &<< UInt32(i &- first) &- 1)
        return bits == 0 ? nil : first &+ bits.trailingZeroBitCount
    }

    /// Counts how many bytes from `start` on satisfy `test` at memory-bandwidth speed.
    ///
    /// Accumulates per-lane match counts across up to 255 vectors (4,080 bytes) inside one
    /// `SIMD16<UInt8>` vector register before performing a single horizontal `vaddlvq_u8` sum!
    @inlinable @inline(__always)
    public func countBytes(from start: Int = 0, where test: (SIMD16<UInt8>) -> ByteMask) -> Int {
        var i = start
        var total = 0
        let ones = SIMD16<UInt8>(repeating: 1)
        let zeros = SIMD16<UInt8>(repeating: 0)

        // Outer batch: up to 127 × 64 bytes (= 8,128 bytes) across 2 independent accumulators
        // (max 254 per lane <= 255) with ZERO horizontal sums inside the inner loop!
        while i &+ 64 <= byteCount {
            var acc0 = zeros
            var acc1 = zeros
            var batches = 0
            while batches < 127 && i &+ 64 <= byteCount {
                let m0 = test(load(fromByteOffset: i, as: SIMD16<UInt8>.self))
                let m1 = test(load(fromByteOffset: i &+ 16, as: SIMD16<UInt8>.self))
                let m2 = test(load(fromByteOffset: i &+ 32, as: SIMD16<UInt8>.self))
                let m3 = test(load(fromByteOffset: i &+ 48, as: SIMD16<UInt8>.self))
                acc0 &+= zeros.replacing(with: ones, where: m0)
                acc1 &+= zeros.replacing(with: ones, where: m1)
                acc0 &+= zeros.replacing(with: ones, where: m2)
                acc1 &+= zeros.replacing(with: ones, where: m3)
                i &+= 64
                batches &+= 1
            }
            total &+= Int(acc0.sum()) &+ Int(acc1.sum())
        }
        while i &+ 16 <= byteCount {
            let n = test(load(fromByteOffset: i, as: SIMD16<UInt8>.self)).nibbles
            total &+= n.nonzeroBitCount &>> 2
            i &+= 16
        }
        if i < byteCount {
            var v = SIMD16<UInt8>()
            let rem = byteCount &- i
            for k in 0..<rem { v[k] = load(fromByteOffset: i &+ k, as: UInt8.self) }
            let validBits = (UInt32(1) &<< UInt32(rem)) &- 1
            total &+= (UInt32(test(v).bits) & validBits).nonzeroBitCount
        }
        return total
    }

    /// Whether every byte from `start` on is ASCII (`< 0x80`), OR-reducing 64 bytes per loop iteration
    /// with zero inner-loop branches and a 4 KB early-exit check.
    @inlinable @inline(__always)
    public func isAllASCII(from start: Int = 0) -> Bool {
        var i = start
        var orAll = SIMD16<UInt8>(repeating: 0)
        while i &+ 64 <= byteCount {
            let limit = Swift.min(byteCount, i &+ 4096)
            while i &+ 64 <= limit {
                let a = load(fromByteOffset: i, as: SIMD16<UInt8>.self) | load(fromByteOffset: i &+ 16, as: SIMD16<UInt8>.self)
                let b = load(fromByteOffset: i &+ 32, as: SIMD16<UInt8>.self) | load(fromByteOffset: i &+ 48, as: SIMD16<UInt8>.self)
                orAll |= (a | b)
                i &+= 64
            }
            if orAll.max() >= 0x80 { return false }
        }
        while i &+ 16 <= byteCount {
            orAll |= load(fromByteOffset: i, as: SIMD16<UInt8>.self)
            i &+= 16
        }
        if orAll.max() >= 0x80 { return false }
        while i < byteCount {
            if load(fromByteOffset: i, as: UInt8.self) >= 0x80 { return false }
            i &+= 1
        }
        return true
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
    /// Which lanes hold at most this byte.
    @inlinable @inline(__always)
    public static func .<= (a: Self, b: UInt8) -> ByteMask { a .<= Self(repeating: b) }
    /// Which lanes hold at least this byte.
    @inlinable @inline(__always)
    public static func .>= (a: Self, b: UInt8) -> ByteMask { a .>= Self(repeating: b) }
    /// A 16-bit mask with bit `i` set whenever lane `i` has its high bit (`0x80`) set.
    @inlinable @inline(__always)
    public var highBitMask: UInt16 { (self .>= 0x80).bits }
}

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
        while i &+ 64 <= byteCount {
            let a = test(sixteen(i)), b = test(sixteen(i &+ 16)), c = test(sixteen(i &+ 32)), d = test(sixteen(i &+ 48))
            if (a .| b .| (c .| d)).nibbles != 0 {
                if a.nibbles != 0 { return i &+ a.first }
                if b.nibbles != 0 { return i &+ 16 &+ b.first }
                return c.nibbles != 0 ? i &+ 32 &+ c.first : i &+ 48 &+ d.first
            }
            i &+= 64
        }
        while i &+ 16 <= byteCount {
            let mask = test(sixteen(i))
            if mask.nibbles != 0 { return i &+ mask.first }
            i &+= 16
        }
        if i >= byteCount { return nil }
        if byteCount >= 16 {
            // The last ones together with what is before them.
            let nibbles = test(sixteen(byteCount &- 16)).nibbles &>> UInt64(4 &* (16 &- (byteCount &- i)))
            return nibbles == 0 ? nil : i &+ nibbles.trailingZeroBitCount &>> 2
        }
        let nibbles = test(last(from: i)).nibbles & .max &>> UInt64(4 &* (16 &- (byteCount &- i)))
        return nibbles == 0 ? nil : i &+ nibbles.trailingZeroBitCount &>> 2
    }

    /// How many bytes from `start` on pass a test, which must judge each byte by itself.
    @inlinable @inline(__always)
    public func countBytes(from start: Int = 0, where test: (SIMD16<UInt8>) -> ByteMask) -> Int {
        var i = start, total = 0
        while i &+ 64 <= byteCount {
            // Each lane counts for itself. After 127 rounds it has room for no more, and only then all are added up.
            var a = SIMD16<UInt8>(), b = a
            let end = i &+ 64 &* Swift.min(127, (byteCount &- i) / 64)
            while i < end {
                a = a.counting(test(sixteen(i))).counting(test(sixteen(i &+ 16)))
                b = b.counting(test(sixteen(i &+ 32))).counting(test(sixteen(i &+ 48)))
                i &+= 64
            }
            total &+= Int(a.sum()) &+ Int(b.sum())
        }
        while i &+ 16 <= byteCount { total &+= test(sixteen(i)).nibbles.nonzeroBitCount &>> 2; i &+= 16 }
        if i >= byteCount { return total }
        return total &+ (test(last(from: i)).bits & .max &>> UInt16(16 &- (byteCount &- i))).nonzeroBitCount
    }

    /// Whether every byte from `start` on is ASCII.
    @inlinable @inline(__always)
    public func isAllASCII(from start: Int = 0) -> Bool {
        var i = start
        while i &+ 64 <= byteCount {
            // 4096 bytes at a time without asking in between.
            var all = SIMD16<UInt8>()
            let end = i &+ 64 &* Swift.min(64, (byteCount &- i) / 64)
            while i < end { all |= sixteen(i) | sixteen(i &+ 16) | (sixteen(i &+ 32) | sixteen(i &+ 48)); i &+= 64 }
            if all.max() >= 0x80 { return false }
        }
        var all = SIMD16<UInt8>()
        while i &+ 16 <= byteCount { all |= sixteen(i); i &+= 16 }
        if i < byteCount { all |= last(from: i) }
        return all.max() < 0x80
    }

    /// 64 bytes, and zeros where there are none any more.
    ///
    /// With ``Swift/SIMD64/bits(where:)`` they become 64 bits, so that arithmetic says for all of them at once what a loop would have to find out byte by byte.
    @inlinable @inline(__always)
    public func block(at i: Int) -> SIMD64<UInt8> {
        if i &+ 64 <= byteCount { return SIMD64(lowHalf: SIMD32(lowHalf: sixteen(i), highHalf: sixteen(i &+ 16)), highHalf: SIMD32(lowHalf: sixteen(i &+ 32), highHalf: sixteen(i &+ 48))) }
        return lastBlock(at: i)
    }
    /// Not inlined, because it happens once for each text, and would only be in the way of the loop.
    @usableFromInline @inline(never)
    func lastBlock(at i: Int) -> SIMD64<UInt8> {
        SIMD64(lowHalf: SIMD32(lowHalf: vector(at: i), highHalf: vector(at: i &+ 16)), highHalf: SIMD32(lowHalf: vector(at: i &+ 32), highHalf: vector(at: i &+ 48)))
    }
    /// 16 bytes, and zeros where there are none any more.
    @inlinable @inline(__always)
    public func vector(at i: Int) -> SIMD16<UInt8> { i &+ 16 <= byteCount ? sixteen(i) : i < byteCount ? last(from: i) : SIMD16() }

    @inlinable @inline(__always) func sixteen(_ i: Int) -> SIMD16<UInt8> { load(fromByteOffset: i, as: SIMD16<UInt8>.self) }
    /// The bytes from `i` on, of which there are fewer than 16, and zeros after them.
    @inlinable @inline(__always) func last(from i: Int) -> SIMD16<UInt8> {
        let n = byteCount &- i
        // Two loads that overlap, and what both have moved into its place.
        if n >= 8 {
            let low = load(fromByteOffset: i, as: UInt64.self), high = load(fromByteOffset: byteCount &- 8, as: UInt64.self)
            return SIMD16(lowHalf: SIMD8(together: low), highHalf: SIMD8(together: n == 8 ? 0 : high &>> UInt64(8 &* (16 &- n))))
        }
        var v: UInt64 = 0
        if n >= 4 {
            v = UInt64(load(fromByteOffset: i, as: UInt32.self)) | UInt64(load(fromByteOffset: byteCount &- 4, as: UInt32.self)) &<< UInt64(8 &* (n &- 4))
        } else {
            for k in 0..<n { v |= UInt64(load(fromByteOffset: i &+ k, as: UInt8.self)) &<< UInt64(8 &* k) }
        }
        return SIMD16(lowHalf: SIMD8(together: v), highHalf: SIMD8())
    }
}

extension OutputSpan<UInt8> {
    /// Appends the first `count` bytes of a vector. That is fast if there is room for all 16, whatever `count` is.
    ///
    ///     text.append(addingCapacity: bytes.count + 16) { out in
    ///         for i in stride(from: 0, to: bytes.count, by: 16) { out.append(bytes.bytes.vector(at: i), count: min(16, bytes.count - i)) }
    ///     }
    @inlinable @inline(__always) @_lifetime(self: copy self)
    public mutating func append(_ vector: SIMD16<UInt8>, count new: Int = 16) {
        guard freeCapacity >= 16 else {
            for i in 0..<new { append(vector[i]) }
            return
        }
        let start = count
        append(repeating: 0, count: 16)
        var span = mutableSpan, bytes = span.mutableBytes
        bytes.storeBytes(of: vector, toByteOffset: start, as: SIMD16<UInt8>.self)
        removeLast(16 &- new)
    }
}

extension SIMD64<UInt8> {
    /// A bit for each byte that passes a test, which looks at 16 at a time. That of the first byte is lowest.
    @inlinable @inline(__always)
    public func bits(where test: (SIMD16<UInt8>) -> ByteMask) -> UInt64 { ByteMask.bits(test(lowHalf.lowHalf), test(lowHalf.highHalf), test(highHalf.lowHalf), test(highHalf.highHalf)) }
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
    /// The highest bit of each lane, that of the first lane lowest.
    @inlinable @inline(__always)
    public var highBitMask: UInt16 { (self .>= 0x80).bits }
    /// One more in each lane where a mask is set.
    @inlinable @inline(__always)
    func counting(_ mask: ByteMask) -> Self { self &+ Self().replacing(with: Self(repeating: 1), where: mask) }
}

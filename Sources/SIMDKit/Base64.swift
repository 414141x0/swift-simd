/// Bytes as text of 64 letters, which survives where only text may go (RFC 4648).
///
///     let text = Base64.encode(bytes.span)
///     guard let bytes = Base64.decode(text.span) else { return }
public enum Base64 {
    /// - Parameter forURLs: Writes `-` and `_` instead of `+` and `/`, and no `=` at the end, so that it can be a part of an address or a name of a file.
    public static func encode(_ bytes: Span<UInt8>, forURLs: Bool = false) -> [UInt8] {
        let count = bytes.count, room = (count &+ 2) / 3 &* 4
        // Whole vectors are written, also at the end. What is too much is taken away again.
        var text = [UInt8](repeating: 0, count: room &+ 16)
        do {
            let raw = bytes.bytes, letters = Letters(forURLs: forURLs)
            var span = text.mutableSpan, out = span.mutableBytes, i = 0, o = 0
            while i &+ 52 <= count {
                out.storeBytes(of: letters.of(raw.sixteen(i)), toByteOffset: o, as: SIMD16<UInt8>.self)
                out.storeBytes(of: letters.of(raw.sixteen(i &+ 12)), toByteOffset: o &+ 16, as: SIMD16<UInt8>.self)
                out.storeBytes(of: letters.of(raw.sixteen(i &+ 24)), toByteOffset: o &+ 32, as: SIMD16<UInt8>.self)
                out.storeBytes(of: letters.of(raw.sixteen(i &+ 36)), toByteOffset: o &+ 48, as: SIMD16<UInt8>.self)
                i &+= 48; o &+= 64
            }
            while i < count {
                out.storeBytes(of: letters.of(i &+ 16 <= count ? raw.sixteen(i) : raw.last(from: i)), toByteOffset: o, as: SIMD16<UInt8>.self)
                i &+= 12; o &+= 16
            }
        }
        let missing = room / 4 &* 3 &- count
        text.removeLast(text.count &- room &+ (forURLs ? missing : 0))
        if !forURLs { for i in 0..<missing { text[room &- 1 &- i] = 0x3D } }
        return text
    }

    /// Reads both kinds of letters, with `=` at the end or without.
    /// - Parameter skippingSpace: Allows spaces and new lines anywhere, as in letters and certificates.
    /// - Returns: Nil if anything else is in it, or if a part is missing.
    public static func decode(_ text: Span<UInt8>, skippingSpace: Bool = false) -> [UInt8]? {
        if skippingSpace, let first = text.bytes.firstByte(where: { $0 .<= 0x20 }) {
            var dense: [UInt8] = [], start = 0, end = first
            dense.reserveCapacity(text.count)
            while true {
                dense.append(addingCapacity: end &- start) { for i in start..<end { $0.append(text[i]) } }
                if end == text.count { return decode(dense.span) }
                guard text[end] == 0x20 || text[end] &- 9 < 5 else { return nil }
                start = end &+ 1
                end = text.bytes.firstByte(from: start) { $0 .<= 0x20 } ?? text.count
            }
        }
        var count = text.count
        if count & 3 == 0, count > 0, text[count &- 1] == 0x3D { count &-= text[count &- 2] == 0x3D ? 2 : 1 }
        guard count & 3 != 1 else { return nil }
        let room = count &* 3 / 4
        var bytes = [UInt8](repeating: 0, count: room &+ 16)
        do {
            let raw = text.bytes
            var span = bytes.mutableSpan, out = span.mutableBytes, i = 0, o = 0, isRight = true
            while i &+ 64 <= count {
                let a = Sixes(raw.sixteen(i)), b = Sixes(raw.sixteen(i &+ 16)), c = Sixes(raw.sixteen(i &+ 32)), d = Sixes(raw.sixteen(i &+ 48))
                // Nobody asks in between whether it is right so far: it nearly always is.
                isRight = isRight && a.kinds.lesser(b.kinds).lesser(c.kinds.lesser(d.kinds)).min() != 0
                out.storeBytes(of: a.bytes, toByteOffset: o, as: SIMD16<UInt8>.self)
                out.storeBytes(of: b.bytes, toByteOffset: o &+ 12, as: SIMD16<UInt8>.self)
                out.storeBytes(of: c.bytes, toByteOffset: o &+ 24, as: SIMD16<UInt8>.self)
                out.storeBytes(of: d.bytes, toByteOffset: o &+ 36, as: SIMD16<UInt8>.self)
                i &+= 64; o &+= 48
            }
            while i < count {
                var v = i &+ 16 <= text.count ? raw.sixteen(i) : raw.last(from: i)
                // An A is six zeros.
                if i &+ 16 > count { v = v.replacing(with: SIMD16(repeating: 0x41), where: Self.places .>= UInt8(count &- i)) }
                let a = Sixes(v)
                isRight = isRight && a.kinds.min() != 0
                out.storeBytes(of: a.bytes, toByteOffset: o, as: SIMD16<UInt8>.self)
                i &+= 16; o &+= 12
            }
            guard isRight else { return nil }
        }
        bytes.removeLast(16)
        return bytes
    }

    private static var places: SIMD16<UInt8> { SIMD16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15) }

    /// 16 letters of the first 12 bytes of a vector.
    private struct Letters {
        let all: SIMD64<UInt8>
        @inline(__always) init(forURLs: Bool) {
            all = SIMD64(
                lowHalf: SIMD32(lowHalf: SIMD16(65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80), highHalf: SIMD16(81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 97, 98, 99, 100, 101, 102)),
                highHalf: SIMD32(
                    lowHalf: SIMD16(103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118),
                    highHalf: SIMD16(119, 120, 121, 122, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, forURLs ? 45 : 43, forURLs ? 95 : 47)))
        }
        @inline(__always) func of(_ v: SIMD16<UInt8>) -> SIMD16<UInt8> {
            // Three bytes as two pairs, of which each has two numbers of six bits.
            let pairs = v.lanes(at: SIMD16(1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10)).uint16s
            return all.lanes(at: (pairs &>> SIMD8(10, 6, 10, 6, 10, 6, 10, 6) & 0x003F | pairs &<< SIMD8(4, 8, 4, 8, 4, 8, 4, 8) & 0x3F00).bytes)
        }
    }

    /// The numbers that 16 letters stand for.
    private struct Sixes {
        /// Not 0 where there is a letter.
        let kinds: SIMD16<UInt8>
        private let sixes: SIMD16<UInt8>

        @inline(__always) init(_ v: SIMD16<UInt8>) {
            // Both halves of a byte say which kinds of letters it can be. It is one if they agree on a kind: 1 is + - /, 2 is a digit, 4 begins with
            // 4 or 6, 8 with 5 or 7, and 16 is _.
            let high = v &>> 4, low = v & 15
            kinds = SIMD16(0, 0, 1, 2, 4, 24, 4, 8, 0, 0, 0, 0, 0, 0, 0, 0).lanes(at: high) & SIMD16(10, 14, 14, 14, 14, 14, 14, 14, 14, 14, 12, 5, 4, 5, 4, 21).lanes(at: low)
            let sixes = v &+ SIMD16(0, 0, 0, 4, 191, 191, 185, 185, 0, 0, 0, 0, 0, 0, 0, 0).lanes(at: high)
            self.sixes = sixes.replacing(with: SIMD16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 62, 0, 62, 0, 63).lanes(at: low), where: kinds & 17 .!= SIMD16())
        }
        /// 12 bytes, and four that mean nothing.
        @inline(__always) var bytes: SIMD16<UInt8> {
            let a = sixes.lanes(at: SIMD16(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 16, 16, 16)), b = sixes.lanes(at: SIMD16(1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 16, 16, 16, 16))
            return a &<< SIMD16(2, 4, 6, 2, 4, 6, 2, 4, 6, 2, 4, 6, 0, 0, 0, 0) | b &>> SIMD16(4, 2, 0, 4, 2, 0, 4, 2, 0, 4, 2, 0, 0, 0, 0, 0)
        }
    }
}

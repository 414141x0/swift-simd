import Foundation
#if DEBUG
@testable import SIMDKit
#else
import SIMDKit
#endif
import Testing

@Test("Bits of a mask, for every lane")
func bits() {
    for m in 0..<1 << 16 {
        var v = SIMD16<UInt8>()
        for i in 0..<16 where m >> i & 1 == 1 { v[i] = 7 }
        guard (v .== SIMD16(repeating: 7)).bits == m, (v .== 7).first == (m == 0 ? 16 : m.trailingZeroBitCount), (v &<< 5).highBitMask == m else { Issue.record("\(m)"); return }
    }
}

@Test("Bits of 64 bytes, also near the end")
func bitsOfBlock() {
    for count in [0, 1, 15, 16, 40, 63, 64, 65, 200] {
        let bytes = (0..<count).map { _ in UInt8.random(in: 1...255) }
        for i in 0...count {
            let bits = bytes.span.bytes.block(at: i).bits { $0 .> 99 }
            let expected = (0..<64).reduce(0 as UInt64) { $0 | (i + $1 < count && bytes[i + $1] > 99 ? 1 << UInt64($1) : 0) }
            #expect(bits == expected)
        }
    }
}

@Test("Lesser and greater")
func order() {
    let a = SIMD4<Float>(1, -2, 3, 0), b = SIMD4<Float>(2, -3, 3, -1)
    #expect(a.lesser(b) == [1, -3, 3, -1] && a.greater(b) == [2, -2, 3, 0])
}

@Test("Unit values become bytes as rounding says")
func bytes() {
    for i in 0...10_000 {
        let x = Float(i) / 10_000, v = SIMD4(x, 1 - x, x * x, 0), want = SIMD4<UInt8>(truncatingIfNeeded: SIMD4<Int32>((v * 255).rounded(.toNearestOrEven)))
        guard v.unitBytes == want, SIMD8(lowHalf: v, highHalf: v).unitBytes == SIMD8(lowHalf: want, highHalf: want) else { Issue.record("\(v)"); return }
    }
}

@Test("Running sums")
func sums() {
    #expect(SIMD8<Float>(1, 2, 3, 4, 5, 6, 7, 8).runningSums == [1, 3, 6, 10, 15, 21, 28, 36])
    #expect(SIMD4<UInt32>(1, 2, 3, .max).runningSums == [1, 3, 6, 5])
}

@Test("The first byte, wherever it is", arguments: 0..<70)
func scanning(count: Int) {
    for start in 0...count {
        #expect([UInt8](repeating: 0, count: count).span.bytes.firstByte(from: start) { $0 .== 1 } == nil)
        for at in 0..<count {
            var b = [UInt8](repeating: 2, count: count)
            b[at] = 1
            if at + 5 < count { b[at + 5] = 1 }
            let want = at >= start ? at : at + 5 < count && at + 5 >= start ? at + 5 : nil
            #expect(b.span.bytes.firstByte(from: start) { $0 .== 1 } == want)
            // What isn't there must not be found.
            #expect(b.span.bytes.firstByte(from: start) { $0 .== 0 } == nil)
        }
    }
}

@Test("Counting bytes, and whether they are ASCII", arguments: [0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 63, 64, 65, 200, 9000, 40_000])
func counting(count: Int) {
    let b = (0..<count).map { UInt8(truncatingIfNeeded: $0 &* 7919 >> 3) }
    for start in Set([0, count / 3, count]) {
        let n = b.span.bytes.countBytes(from: start) { $0 .> 99 }
        #expect(n == b[start...].count { $0 > 99 })
    }
    let ones = [UInt8](repeating: 1, count: count), all = ones.span.bytes.countBytes { $0 .== 1 }
    #expect(all == count)
    var plain = b.map { $0 & 127 }
    func isPlain(from start: Int = 0) -> Bool { plain.span.bytes.isAllASCII(from: start) }
    #expect(isPlain())
    for at in Set([0, count / 2, count - 1]) where at >= 0 && at < count {
        plain[at] |= 128
        #expect(!isPlain() && isPlain(from: at + 1))
        plain[at] &= 127
    }
}

@Test("Lanes apart, together and wider")
func lanes() {
    let v = SIMD16<UInt8>(truncatingIfNeeded: SIMD16<Int>(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 250)), (even, odd) = v.deinterleaved()
    #expect(even == [0, 2, 4, 6, 8, 10, 12, 14] && odd == [1, 3, 5, 7, 9, 11, 13, 250] && v.widened == SIMD16<UInt16>(truncatingIfNeeded: v) && odd.widened[7] == 250)
    #expect(v.pairwiseSums(with: v &+ 1)[7] == 8 && v.pairwiseSums(with: v &+ 1)[8] == 3 && v.uint16s[1] == 0x0302 && v.uint16s.bytes == v && v.uint16s.widened[1] == 0x0302)
    #expect(v.or(.zero, mask: SIMD16(repeating: 0x0F)) == v & 0x0F)
}

/// Against the C library.
@Suite struct MathsTests {
    /// The most that eight numbers are off, over many in a range, as a share of what is right or of `least`.
    private func worst(_ range: ClosedRange<Float>, least: Double = 0, _ f: (SIMD8<Float>) -> SIMD8<Float>, _ right: (Double) -> Double) -> Double {
        var g = SystemRandomNumberGenerator(), most = 0.0
        for _ in 0..<20_000 {
            let x = SIMD8<Float>.random(in: range, using: &g), y = f(x)
            for i in 0..<8 { let r = right(Double(x[i])); most = max(most, abs(Double(y[i]) - r) / max(abs(r), least)) }
        }
        return most
    }
    @Test func `eight numbers at once are right to about a part in a million`() {
        #expect(worst(1e-6...1000, least: 1, { $0.log2() }, { Foundation.log2($0) }) < 3e-7)
        #expect(worst(-20...20, { $0.exp2() }, { Foundation.exp2($0) }) < 3e-7)
        #expect(worst(1e-4...4, { $0.power(2.4) }, { Foundation.pow($0, 2.4) }) < 4e-6)
        #expect(worst(-50...50, least: 1e-3, { $0.cubeRoot() }, { Foundation.cbrt($0) }) < 3e-7)
        #expect(worst(-100...100, least: 1, { $0.sineAndCosine().sine }, { Foundation.sin($0) }) < 4e-7)
        #expect(worst(-100...100, least: 1, { $0.sineAndCosine().cosine }, { Foundation.cos($0) }) < 4e-7)
        for x in [-3, -0.2, 0.4, 5] as [Float] { #expect(worst(-9...9, least: 1, { .angle(y: $0, x: SIMD8(repeating: x)) }, { atan2($0, Double(x)) }) < 5e-7) }
    }
    @Test func `the edges are what one expects`() {
        let v = SIMD8<Float>(0, -1, 1, 8, -8, 0.5, 1e-30, 1e30)
        #expect(v.power(2)[0] == 0 && v.power(2)[1] == 0 && v.cubeRoot()[0] == 0 && v.cubeRoot()[4] == -2 && v.cubeRoot()[3] == 2)
        #expect(SIMD8<Float>.angle(y: .zero, x: v)[1] == .pi && SIMD8<Float>.angle(y: .zero, x: .zero) == .zero)
        #expect(SIMD8<Float>(repeating: -1000).exp2()[0] < 2e-38 && SIMD8<Float>(repeating: 1000).exp2()[0].isFinite)
    }
    @Test func `single numbers are right to about the last digits`() {
        for i in 1...2000 {
            let x = Double(i) / 37
            #expect(abs(Maths.log2(x) - Foundation.log2(x)) < 1e-14 && abs(Maths.power(x, 1 / 2.4) / pow(x, 1 / 2.4) - 1) < 2e-14 && abs(Maths.cubeRoot(-x) + cbrt(x)) < 1e-14)
            let (s, c) = Maths.sineAndCosine(x)
            #expect(abs(s - sin(x)) < 1e-14 && abs(c - cos(x)) < 1e-14 && abs(Maths.angle(y: x - 20, x: 3 - x) - atan2(x - 20, 3 - x)) < 1e-14)
        }
    }
}

/// Against the same lane by lane, with numbers of which many are at the ends of their range.
@Suite struct IntegerTests {
    private func some<V: SIMD>(_ t: V.Type = V.self) -> V where V.Scalar: FixedWidthInteger {
        var v = V()
        for i in 0..<v.scalarCount { v[i] = [.min, .max, 0, .min + 1, .max - 1, .random(in: .min ... .max), .random(in: .min ... .max), .random(in: 0...9)].randomElement()! }
        return v
    }
    private func same<A: SIMD, R: SIMD>(_ r: R, _ a: A, _ b: A, _ f: (Int, Int) -> Int, _ line: Int = #line) where A.Scalar: FixedWidthInteger, R.Scalar: FixedWidthInteger {
        for i in 0..<r.scalarCount { #expect(Int(r[i]) == f(Int(a[i]), Int(b[i])), "line \(line): \(a) \(b)") }
    }
    @Test func `each lane is what arithmetic says`() {
        for _ in 0..<500 {
            let a = some(SIMD16<UInt8>.self), b = some(SIMD16<UInt8>.self), c = some(SIMD8<UInt8>.self), d = some(SIMD8<UInt8>.self)
            same(a.distance(to: b), a, b) { abs($0 - $1) }; same(c.distance(to: d), c, d) { abs($0 - $1) }
            same(a.addingClamped(b), a, b) { min($0 + $1, 255) }; same(c.addingClamped(d), c, d) { min($0 + $1, 255) }
            same(a.subtractingClamped(b), a, b) { max($0 - $1, 0) }; same(c.subtractingClamped(d), c, d) { max($0 - $1, 0) }
            same(a.mean(with: b), a, b) { ($0 + $1 + 1) / 2 }; same(c.mean(with: d), c, d) { ($0 + $1 + 1) / 2 }
            same(c.products(d), c, d) { $0 * $1 }
            let e = some(SIMD8<Int16>.self), f = some(SIMD8<Int16>.self), g = some(SIMD8<UInt16>.self), h = some(SIMD8<UInt16>.self)
            func fit(_ v: Int) -> Int { Int(Int16(clamping: v)) }
            same(e.distance(to: f), e, f) { Int(Int16(truncatingIfNeeded: abs($0 - $1))) }; same(g.distance(to: h), g, h) { abs($0 - $1) }
            same(e.addingClamped(f), e, f) { fit($0 + $1) }; same(g.addingClamped(h), g, h) { min($0 + $1, 65535) }
            same(e.subtractingClamped(f), e, f) { fit($0 - $1) }; same(g.subtractingClamped(h), g, h) { max($0 - $1, 0) }
            same(e.magnitudes, e, e) { a, _ in Int(Int16(truncatingIfNeeded: abs(a))) }
            same(e.products(f), e, f) { $0 * $1 }; same(g.products(h), g, h) { $0 * $1 }; same(e.products(-7), e, e) { a, _ in a * -7 }
            same(e.times(fraction: f), e, f) { fit(($0 * $1 + 1 << 14) >> 15) }
            for n in -15...15 {
                let s = SIMD8<Int16>(repeating: Int16(n))
                same(e.shifted(by: s), e, e) { a, _ in Int(Int16(truncatingIfNeeded: n < 0 ? a >> -n : a << n)) }
                same(g.shifted(by: s), g, g) { a, _ in Int(UInt16(truncatingIfNeeded: n < 0 ? a >> -n : a << n)) }
                same(g.lowHalf.shifted(by: s.lowHalf), g, g) { a, _ in Int(UInt16(truncatingIfNeeded: n < 0 ? a >> -n : a << n)) }
                same(e.roundedShifted(by: s), e, e) { a, _ in Int(Int16(truncatingIfNeeded: n < 0 ? (a + 1 << (-n - 1)) >> -n : a << n)) }
                same(g.roundedShifted(by: s), g, g) { a, _ in Int(UInt16(truncatingIfNeeded: n < 0 ? (a + 1 << (-n - 1)) >> -n : a << n)) }
            }
            let i = some(SIMD8<Int32>.self), u = some(SIMD8<UInt32>.self)
            same(SIMD8<Int16>(clamping: i), i, i) { a, _ in fit(a) }; same(SIMD8<UInt16>(clamping: i), i, i) { a, _ in min(max(a, 0), 65535) }; same(SIMD8<UInt16>(clamping: u), u, u) { a, _ in min(a, 65535) }
            same(SIMD8<UInt8>(clamping: e), e, e) { a, _ in min(max(a, 0), 255) }; same(SIMD8<UInt8>(clamping: g), g, g) { a, _ in min(a, 255) }
            same(i.magnitudes, i, i) { a, _ in Int(Int32(truncatingIfNeeded: abs(a))) }; same(i.roundedShifted(by: -9), i, i) { a, _ in (a + 256) >> 9 }
            same(g.or(h, mask: SIMD8(repeating: 0xFF0)), g, h) { $0 & 0xFF0 | $1 & ~0xFF0 }; same(g.lowHalf.or(h.lowHalf, mask: SIMD4(repeating: 0xFF0)), g, h) { $0 & 0xFF0 | $1 & ~0xFF0 }
        }
    }
    @Test func `all lanes become one`() {
        func all<V: SIMD>(_ v: V) -> [Int] where V.Scalar: FixedWidthInteger { (0..<v.scalarCount).map { Int(v[$0]) } }
        for _ in 0..<500 {
            let a = some(SIMD16<UInt8>.self), e = some(SIMD8<Int16>.self), g = some(SIMD8<UInt16>.self), i = some(SIMD8<Int32>.self)
            #expect(Int(a.min()) == all(a).min() && Int(a.max()) == all(a).max() && Int(a.sum()) == all(a).reduce(0, +))
            #expect(Int(e.min()) == all(e).min() && Int(e.max()) == all(e).max() && Int(e.sum()) == all(e).reduce(0, +))
            #expect(Int(g.min()) == all(g).min() && Int(g.max()) == all(g).max() && Int(g.sum()) == all(g).reduce(0, +))
            #expect(Int(i.min()) == all(i).min() && Int(i.max()) == all(i).max() && Int(i.lowHalf.min()) == all(i.lowHalf).min() && Int(i.lowHalf.max()) == all(i.lowHalf).max())
            #expect(SIMD8<UInt8>(together: a.lowHalf.together) == a.lowHalf && a.lowHalf.together & 255 == UInt64(a[0]))
            #expect(SIMD4<UInt16>(together: g.lowHalf.together) == g.lowHalf && g.lowHalf.together >> 48 == UInt64(g[3]))
            #expect(SIMD8<Int16>(bytes: e.bytes) == e && e.bytes[2] == UInt8(truncatingIfNeeded: e[1]))
        }
    }
    @Test func `lanes are looked up`() {
        let t = SIMD64<UInt8>((0..<64).map { UInt8($0 * 3 + 1) })
        for _ in 0..<500 {
            var i = some(SIMD16<UInt8>.self)
            i = i.replacing(with: i & 63, where: i .< 200)
            let one = t.lowHalf.lowHalf.lanes(at: i), two = t.lowHalf.lanes(at: i), four = t.lanes(at: i)
            for k in 0..<16 { let n = Int(i[k]); #expect(one[k] == (n < 16 ? t[n] : 0) && two[k] == (n < 32 ? t[n] : 0) && four[k] == (n < 64 ? t[n] : 0)) }
        }
        let n = SIMD16<Int16>((0..<16).map { Int16($0 * 1000 - 5000) })
        #expect(n.lanes(atBytes: SIMD16(6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)) == SIMD8((3..<11).map { Int16($0 * 1000 - 5000) }))
    }
    @Test func `the lesser and the greater, however wide`() {
        func check<V: SIMD>(_ a: V, _ b: V, _ l: V, _ g: V) where V.Scalar: FixedWidthInteger { for i in 0..<a.scalarCount { #expect(l[i] == min(a[i], b[i]) && g[i] == max(a[i], b[i])) } }
        for _ in 0..<100 {
            do { let a = some(SIMD32<UInt8>.self), b = some(SIMD32<UInt8>.self); check(a, b, a.lesser(b), a.greater(b)) }
            do { let a = some(SIMD8<Int8>.self), b = some(SIMD8<Int8>.self); check(a, b, a.lesser(b), a.greater(b)) }
            do { let a = some(SIMD16<Int16>.self), b = some(SIMD16<Int16>.self); check(a, b, a.lesser(b), a.greater(b)) }
            do { let a = some(SIMD8<UInt16>.self), b = some(SIMD8<UInt16>.self); check(a, b, a.lesser(b), a.greater(b)) }
            do { let a = some(SIMD4<Int32>.self), b = some(SIMD4<Int32>.self); check(a, b, a.lesser(b), a.greater(b)) }
            do { let a = some(SIMD16<UInt32>.self), b = some(SIMD16<UInt32>.self); check(a, b, a.lesser(b), a.greater(b)) }
        }
    }
    @Test func `products are added by fours`() {
        let a = some(SIMD16<Int8>.self), b = some(SIMD16<Int8>.self), c = some(SIMD16<UInt8>.self), d = some(SIMD16<UInt8>.self)
        let r = SIMD4<Int32>(repeating: 5).adding(products: a, b), s = SIMD4<UInt32>(repeating: 5).adding(products: c, d)
        for k in 0..<4 {
            #expect(Int(r[k]) == 5 + (4 * k..<4 * k + 4).reduce(0) { $0 + Int(a[$1]) * Int(b[$1]) })
            #expect(Int(s[k]) == 5 + (4 * k..<4 * k + 4).reduce(0) { $0 + Int(c[$1]) * Int(d[$1]) })
        }
        #if DEBUG
        // What iPhones get has to be the same, also for the largest numbers.
        for (a, b) in [(a, b), (SIMD16(repeating: -128), SIMD16(repeating: -128)), (SIMD16(repeating: -128), SIMD16(repeating: 127))] { #expect(r.addingInPairs(a, b) == r.adding(products: a, b)) }
        for (c, d) in [(c, d), (SIMD16(repeating: 255), SIMD16(repeating: 255))] { #expect(s.addingInPairs(c, d) == s.adding(products: c, d)) }
        #endif
    }
    @Test func `fractions become whole`() {
        let v = SIMD8<Float>(1.5, -1.5, 2.5, 1e20, -1e20, .nan, 0.4999, -7.9)
        #expect(v.whole == SIMD8(1, -1, 2, .max, .min, 0, 0, -7) && v.nearest == SIMD8(2, -2, 2, .max, .min, 0, 0, -8))
        #expect(v.lowHalf.max() == 1e20 && v.lowHalf.min() == -1.5 && SIMD4<Float>(1, 2, 3, 4).sum() == 10)
    }
}

@Suite struct Base64Tests {
    @Test func `it is the same as Foundation's, however long`() {
        for count in Array(0..<200) + [1000, 4099] {
            let bytes = (0..<count).map { _ in UInt8.random(in: 0...255) }, text = Data(bytes).base64EncodedString()
            let url = text.filter { $0 != "=" }.map { $0 == "+" ? "-" : $0 == "/" ? "_" : $0 }
            #expect(String(decoding: Base64.encode(bytes.span), as: UTF8.self) == text)
            #expect(Base64.encode(bytes.span, forURLs: true) == Array(String(url).utf8))
            for t in [text, String(url), text.replacing("=", with: "")] { #expect(Base64.decode(Array(t.utf8).span) == bytes, "\(t)") }
            #expect(Base64.decode(Array(Data(bytes).base64EncodedString(options: [.lineLength64Characters, .endLineWithCarriageReturn, .endLineWithLineFeed]).utf8).span, skippingSpace: true) == bytes)
        }
    }
    @Test func `every byte that is no letter is found, wherever it is`() {
        let letters = Set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/-_".utf8)
        for count in [4, 6, 15, 16, 20, 64, 90, 131] {
            for place in 0..<count {
                for byte in UInt8.min...255 {
                    var text = [UInt8](repeating: 0x51, count: count)
                    text[place] = byte
                    let isEnd = count % 4 == 0 && place == count - 1 && byte == 0x3D
                    #expect((Base64.decode(text.span) != nil) == (letters.contains(byte) || isEnd), "\(byte) at \(place) of \(count)")
                }
            }
        }
        for bad in ["A", "AAAAA", "=", "==", "===", "A===", "AA=", "AAA==", "AAAA=", "AAAA====", "AA==AAAA", "AA A"] { #expect(Base64.decode(Array(bad.utf8).span) == nil, "\(bad)") }
        #expect(Base64.decode(Array("AA\u{1}AA".utf8).span, skippingSpace: true) == nil)
    }
}

@Test func `Vectors are appended, with room and without`() {
    for count in 0...100 {
        let bytes = (0..<count).map { UInt8($0) }
        for room in [0, 7, 16] {
            let copy = [UInt8](capacity: count + room) { out in
                for i in stride(from: 0, to: count, by: 16) { out.append(bytes.span.bytes.vector(at: i), count: min(16, count - i)) }
            }
            #expect(copy == bytes)
        }
    }
    let two: [UInt8] = [98, 99]
    #expect(two.span.bytes.vector(at: 0) == SIMD16(98, 99, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) && two.span.bytes.vector(at: 2) == SIMD16())
}

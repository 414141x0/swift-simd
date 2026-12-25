import SIMDKit
import Testing

@Test("Bits of a mask, for every lane")
func bits() {
    for m in 0..<1 << 16 {
        var v = SIMD16<UInt8>()
        for i in 0..<16 where m >> i & 1 == 1 { v[i] = 7 }
        guard (v .== SIMD16(repeating: 7)).bits == m else { Issue.record("\(m)"); return }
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
func sums() { #expect(SIMD8<Float>(1, 2, 3, 4, 5, 6, 7, 8).runningSums == [1, 3, 6, 10, 15, 21, 28, 36]) }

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

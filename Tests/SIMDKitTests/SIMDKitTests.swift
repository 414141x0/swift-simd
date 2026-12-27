import Foundation
import SIMDKit
import Foundation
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

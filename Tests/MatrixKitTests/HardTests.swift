import MatrixKit
import Testing

/// Matrices that are known to be difficult: where values are almost the same, or differ by more than a number can hold, or where halves have next to nothing to do with each other.
enum Hard: String, CaseIterable, CustomTestStringConvertible {
    case any, graded, alike, flat, steps, one, zero, glued, wilkinson, kahan, constant, arrow, huge, tiny, almostDiagonal
    var testDescription: String { rawValue }

    /// Directions at right angles that have nothing to do with the matrix they are used for.
    private static func directions(_ n: Int, _ seed: UInt64) -> [Double] { let a: [Double] = some(n * n, seed); return QR(MatrixSpan(a.span, rows: n, columns: n)).makeDirections() }
    private static func with(_ values: [Double], isSymmetric: Bool) -> [Double] {
        let n = values.count, q = directions(n, 3), p = isSymmetric ? q : directions(n, 4)
        return product(turned(q, rows: n, columns: n), (0..<n * n).map { values[$0 / n] * p[$0] }, rows: n, inner: n, columns: n)
    }
    private static func band(_ n: Int, _ diagonal: (Int) -> Double, _ beside: (Int) -> Double) -> [Double] {
        (0..<n * n).map { let r = $0 / n, c = $0 % n; return r == c ? diagonal(r) : abs(r - c) == 1 ? beside(min(r, c)) : 0 }
    }
    func numbers(_ n: Int, isSymmetric: Bool) -> [Double] {
        func symmetric(_ a: [Double]) -> [Double] { isSymmetric ? zip(a, turned(a, rows: n, columns: n)).map { ($0 + $1) / 2 } : a }
        switch self {
        case .any: return symmetric(some(n * n))
        case .graded: return symmetric(Self.with((0..<n).map { .init(sign: .plus, exponent: -$0 * 60 / n, significand: 1) }, isSymmetric: isSymmetric))
        case .alike: return symmetric(Self.with((0..<n).map { $0 % 3 == 0 ? 1 : 2 }, isSymmetric: isSymmetric))
        case .flat: return symmetric(Self.with((0..<n).map { $0 < 3 ? 1 : 0 }, isSymmetric: isSymmetric))
        case .steps: return (0..<n * n).map { $0 % n == $0 / n ? Double($0 / n / 5) : 0 }
        case .one: return MatrixKitTests.one(n)
        case .zero: return [Double](repeating: 0, count: n * n)
        // Blocks that are all the same, with almost nothing in between.
        case .glued: return Self.band(n, { abs(Double($0 % 21) - 10) }, { $0 % 21 == 20 ? 1e-7 : 1 })
        case .wilkinson: return Self.band(n, { abs(Double($0) - Double(n - 1) / 2) }, { _ in 1 })
        case .kahan: return symmetric((0..<n * n).map { let r = $0 / n, c = $0 % n, s = 0.95; var k = 1.0; for _ in 0..<r { k *= s }; return r == c ? k : c > r ? -0.3 * k : 0 })
        case .constant: return [Double](repeating: 3, count: n * n)
        case .arrow: return (0..<n * n).map { let r = $0 / n, c = $0 % n; return r == c ? Double(r) : r == 0 || c == 0 ? 1 : 0 }
        case .huge: return symmetric(some(n * n)).map { $0 * 1e30 }
        case .tiny: return symmetric(some(n * n)).map { $0 * 1e-32 }
        case .almostDiagonal: return symmetric((0..<n * n).map { $0 % n == $0 / n ? 1 + Double($0 / n) * 1e-9 : 1e-10 * Double($0 % 7) })
        }
    }
}

@Suite struct HardTests {
    /// How far the sum of all directions is from the matrix, and how far they are from being at right angles, in units of the last place. Both may grow with the size, but slowly.
    private func check<N: MatrixElement>(_ a: [N], _ m: Int, _ n: Int, _ values: [N], _ to: [N], _ from: [N], _ what: String) {
        let k = values.count, limit = N(m + n) + 30
        #expect(off(product(from, turned(from, rows: k, columns: n), rows: k, inner: n, columns: k), one(k)) < limit, "right angles, from: \(what)")
        #expect(off(product(to, turned(to, rows: k, columns: m), rows: k, inner: m, columns: k), one(k)) < limit, "right angles, to: \(what)")
        let most = values.reduce(0) { max($0, abs($1)) }, scale = most == 0 ? 1 : most, back = product(turned(to, rows: k, columns: m), (0..<k * n).map { values[$0 / n] / scale * from[$0] }, rows: m, inner: k, columns: n)
        #expect(zip(back, a).allSatisfy { abs($0 - $1 / scale) <= limit * .ulpOfOne }, "the whole: \(what)")
    }
    private static let sizes = [1, 2, 5, 31, 32, 33, 63, 64, 65, 66, 100, 129, 200]

    @Test(arguments: sizes) func `axes of hard matrices`(_ n: Int) {
        func all<N: MatrixElement>(_: N.Type) {
            // One after the other in the same memory. Nothing of what was there before may be left.
            var axes = Axes<N>(MatrixSpan([N](repeating: 7, count: n * n).span, rows: n, columns: n))
            for hard in Hard.allCases {
                let a = hard.numbers(n, isSymmetric: true).map { N($0) }, span = MatrixSpan(a.span, rows: n, columns: n), what = "\(hard), \(n), \(N.self)"
                axes.update(span)
                check(a, n, n, axes.values, axes.directions, axes.directions, what)
                #expect(zip(axes.values, axes.values.dropFirst()).allSatisfy { $0 <= $1 }, "order: \(what)")
                #expect(off(Axes.values(of: span), axes.values) < N(n) + 10 || hard == .zero, "only values: \(what)")
            }
        }
        all(Float.self); all(Double.self)
    }
    @Test(arguments: sizes) func `hard matrices are stretched`(_ n: Int) {
        func all<N: MatrixElement>(_: N.Type) {
            var parts = Stretching<N>(MatrixSpan([N](repeating: 7, count: n * n).span, rows: n, columns: n))
            for hard in Hard.allCases {
                let a = hard.numbers(n, isSymmetric: false).map { N($0) }, span = MatrixSpan(a.span, rows: n, columns: n), what = "\(hard), \(n), \(N.self)"
                parts.update(span)
                check(a, n, n, parts.values, parts.to, parts.from, what)
                #expect(zip(parts.values, parts.values.dropFirst()).allSatisfy { $0 >= $1 } && parts.values.allSatisfy { $0 >= 0 }, "order: \(what)")
                #expect(off(Stretching.values(of: span), parts.values) < N(n) + 10 || hard == .zero, "only values: \(what)")
            }
        }
        all(Float.self); all(Double.self)
    }
    @Test(arguments: [(300, 40), (40, 300), (65, 64), (64, 65), (130, 129)]) func `high and wide ones in the same memory`(_ m: Int, _ n: Int) {
        func all<N: MatrixElement>(_: N.Type) {
            var parts = Stretching<N>(MatrixSpan([N](repeating: 7, count: m * n).span, rows: m, columns: n))
            for seed in 1...3 as ClosedRange<UInt64> {
                let a: [N] = some(m * n, seed), span = MatrixSpan(a.span, rows: m, columns: n)
                parts.update(span)
                check(a, m, n, parts.values, parts.to, parts.from, "\(m) × \(n), \(N.self)")
                #expect(off(Stretching.values(of: span), parts.values) < N(m + n))
            }
        }
        all(Float.self); all(Double.self)
    }
    @Test func `what isn't a number stays so`() {
        for n in [3, 40, 70] {
            for bad in [Float.nan, .infinity] {
                var a: [Float] = some(n * n)
                a[n * n - 2] = bad; a[n * (n - 1) - 1] = bad
                let span = MatrixSpan(a.span, rows: n, columns: n), axes = Axes(span), parts = Stretching(span), lu = LU(span)
                #expect(axes.values.allSatisfy { $0.isNaN } && parts.values.allSatisfy { $0.isNaN } && parts.to.allSatisfy { $0.isNaN })
                #expect(!lu.determinant.isFinite || lu.isSingular)
            }
        }
    }
}

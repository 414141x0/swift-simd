import MatrixKit
import Testing

/// Numbers that have nothing in common, the same each time.
private func some<N: MatrixElement>(_ count: Int, _ seed: UInt64 = 1) -> [N] {
    var s = seed &* 0x9E37_79B9_7F4A_7C15
    return (0..<count).map { _ in s ^= s << 13; s ^= s >> 7; s ^= s << 17; return N(Double(s >> 11) / Double(1 << 53) * 2 - 1) }
}
private func product<N: MatrixElement>(_ a: [N], _ b: [N], rows: Int, inner: Int, columns: Int) -> [N] {
    var c = [N](repeating: 0, count: rows * columns), all = c.mutableSpan
    all.add(product: MatrixSpan(a.span, rows: rows, columns: inner), MatrixSpan(b.span, rows: inner, columns: columns))
    return c
}
private func turned<N>(_ a: [N], rows: Int, columns: Int) -> [N] { (0..<columns).flatMap { c in (0..<rows).map { a[$0 * columns + c] } } }
/// The largest difference, in units of the last place of the largest number.
private func off<N: MatrixElement>(_ a: [N], _ b: [N]) -> N {
    guard a.count == b.count else { return .infinity }
    let most = b.reduce(0) { max($0, abs($1)) }
    return zip(a, b).reduce(0) { max($0, abs($1.0 - $1.1)) } / (most == 0 ? 1 : most) / .ulpOfOne
}
private func one<N: MatrixElement>(_ n: Int) -> [N] { (0..<n * n).map { $0 / n == $0 % n ? 1 : 0 } }

@Suite struct PartsTests {
    /// Around where blocks begin, and more than one of them.
    @Test(arguments: [1, 2, 3, 4, 7, 16, 47, 48, 49, 100, 150, 260]) func `equations are solved`(_ n: Int) {
        func check<N: MatrixElement>(_: N.Type) {
            let a: [N] = some(n * n), parts = LU(MatrixSpan(a.span, rows: n, columns: n))
            #expect(!parts.isSingular)
            // What is left over, and not how far off the solution is: that is a matter of the matrix.
            for columns in [1, 3, 64] {
                let b: [N] = some(n * columns, 2)
                var x = b, all = x.mutableSpan
                parts.solve(&all)
                let most = x.reduce(0) { max($0, abs($1)) }, back = product(a, x, rows: n, inner: n, columns: columns)
                #expect(zip(back, b).allSatisfy { abs($0 - $1) <= max(most, 1) * .ulpOfOne * N(n) * 4 }, "\(N.self), \(columns) columns")
            }
            // A matrix times itself turned, and some more on the diagonal, is positive.
            var s = product(a, turned(a, rows: n, columns: n), rows: n, inner: n, columns: n)
            for i in 0..<n { s[i * n + i] += 1 }
            guard let root = Cholesky(MatrixSpan(s.span, rows: n, columns: n)) else { Issue.record("It is positive"); return }
            #expect(off(product(root.lower, turned(root.lower, rows: n, columns: n), rows: n, inner: n, columns: n), s) < N(n) + 8)
            let b: [N] = some(n * 5, 3)
            var x = b, y = b
            do { var all = x.mutableSpan; root.solve(&all) }
            do { var all = y.mutableSpan; LU(MatrixSpan(s.span, rows: n, columns: n)).solve(&all) }
            #expect(off(x, y) < N(n * n) * 20 + 100)
        }
        check(Float.self); check(Double.self)
    }
    @Test func `small ones that everybody can work out`() {
        let a = Matrix<2, 2, Double>([1, 2, 3, 4])
        #expect(abs(a.determinant + 2) < 1e-15)
        #expect(off(a.inverse!.values, [-2, 1, 1.5, -0.5]) < 4)
        #expect(off(a.solution(for: Matrix<2, 1, Double>([5, 11]))!.values, [1, 2]) < 4)
        // Rows have to change places here, and here one follows from the other.
        #expect(Matrix<2, 2, Float>([0, 1, 1, 0]).inverse == Matrix<2, 2, Float>([0, 1, 1, 0]) && Matrix<2, 2, Float>([0, 1, 1, 0]).determinant == -1)
        #expect(Matrix<2, 2, Float>([1, 2, 2, 4]).inverse == nil && Matrix<2, 2, Float>([1, 2, 2, 4]).determinant == 0)
        #expect(Cholesky(Matrix<2, 2, Float>([1, 2, 2, 1]).span) == nil)
        #expect(LU(Matrix<0, 0, Float>().span).determinant == 1)
        let axes = Axes(Matrix<2, 2, Double>([2, 1, 1, 2]).span)
        #expect(off(axes.values, [1, 3]) < 4 && abs(abs(axes[1][2]) - 0.5.squareRoot()) < 1e-15)
        #expect(off(Stretching(Matrix<2, 3, Double>([3, 0, 0, 0, -4, 0]).span).values, [4, 3]) < 4)
    }
    @Test(arguments: [(1, 1), (5, 5), (5, 3), (3, 5), (40, 31), (33, 64), (100, 100), (200, 70), (70, 200)]) func `directions stand at right angles`(_ m: Int, _ n: Int) {
        func check<N: MatrixElement>(_: N.Type, _ a: [N], rank: Int, _ what: String) {
            let k = min(m, n), parts = QR(MatrixSpan(a.span, rows: m, columns: n)), most = N(m + n) * 2 + 20
            func areRight(_ v: [N], _ wide: Int) -> Bool { off(product(v, turned(v, rows: k, columns: wide), rows: k, inner: wide, columns: k), one(k)) < most }
            #expect(areRight(parts.directions, m) && off(product(turned(parts.directions, rows: k, columns: m), parts.upper, rows: m, inner: k, columns: n), a) < most, "\(what), \(N.self)")
            #expect((0..<k).allSatisfy { r in (0..<r).allSatisfy { parts.upper[r * n + $0] == 0 } })
            let s = Stretching(MatrixSpan(a.span, rows: m, columns: n))
            #expect(areRight(s.from, n) && areRight(s.to, m) || rank < k, "\(what), \(N.self)")
            #expect(zip(s.values, s.values.dropFirst()).allSatisfy { $0 >= $1 } && s.values.allSatisfy { $0 >= 0 } && s.rank == rank, "\(what), \(N.self): \(s.rank)")
            let stretched = (0..<k * n).map { s.values[$0 / n] * s.from[$0] }
            #expect(off(product(turned(s.to, rows: k, columns: m), stretched, rows: m, inner: k, columns: n), a) < most, "\(what), \(N.self)")
            // What undoes it: there and back and there again is the same as there.
            let back = product(product(a, s.inverse, rows: m, inner: n, columns: m), a, rows: m, inner: m, columns: n)
            #expect(off(back, a) < most * 40, "\(what), \(N.self)")
        }
        check(Float.self, some(m * n), rank: min(m, n), "any"); check(Double.self, some(m * n), rank: min(m, n), "any")
        // Squares of these are too small or too large to be kept.
        check(Float.self, some(m * n).map { $0 * 1e-30 }, rank: min(m, n), "tiny"); check(Double.self, some(m * n).map { $0 * 1e200 }, rank: min(m, n), "huge")
        if min(m, n) > 2 { check(Double.self, product(some(m * 2), some(2 * n, 5), rows: m, inner: 2, columns: n), rank: 2, "flat") }
    }
    @Test(arguments: [1, 2, 3, 10, 33, 64, 150]) func `axes are found`(_ n: Int) {
        func check<N: MatrixElement>(_: N.Type) {
            let b: [N] = some(n * n), a = zip(b, turned(b, rows: n, columns: n)).map { $0 + $1 }, axes = Axes(MatrixSpan(a.span, rows: n, columns: n)), v = axes.directions
            #expect(off(product(v, turned(v, rows: n, columns: n), rows: n, inner: n, columns: n), one(n)) < N(n) * 4 + 20)
            #expect(zip(axes.values, axes.values.dropFirst()).allSatisfy { $0 <= $1 })
            let stretched = (0..<n * n).map { axes.values[$0 / n] * v[$0] }
            #expect(off(product(turned(v, rows: n, columns: n), stretched, rows: n, inner: n, columns: n), a) < N(n) * 4 + 20)
        }
        check(Float.self); check(Double.self)
        // All alike, and nothing at all.
        #expect(Axes(MatrixSpan(one(n).span, rows: n, columns: n) as MatrixSpan<Double>).values == [Double](repeating: 1, count: n))
        #expect(Stretching(MatrixSpan([Double](repeating: 0, count: n * n).span, rows: n, columns: n)).values == [Double](repeating: 0, count: n))
    }
    @Test func `a line through points`() {
        // y = 2x + 1, and something is off at each point, so that the best line is known.
        let x: [Double] = [0, 1, 2, 3], y: [Double] = [1.1, 2.9, 4.9, 7.1], a: [Double] = x.flatMap { [$0, 1] }, alike: [Double] = [1, 2, 2, 4, 3, 6]
        #expect(off(QR(MatrixSpan(a.span, rows: 4, columns: 2)).leastSquares(y)!, [2, 1]) < 20)
        #expect(QR(MatrixSpan(alike.span, rows: 3, columns: 2)).leastSquares([1, 2, 3]) == nil)
    }
}

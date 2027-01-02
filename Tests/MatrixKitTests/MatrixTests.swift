import MatrixKit
import Testing

/// Whole numbers, so that every way to add them up gives the same.
private func numbers<N: MatrixElement>(_ count: Int, _ seed: Int) -> [N] { (0..<count).map { N(($0 &* 7919 &+ seed) % 17 - 8) } }
private func slowly<N: MatrixElement>(_ a: [N], _ b: [N], _ m: Int, _ k: Int, _ n: Int) -> [N] {
    var c = [N](repeating: 0, count: m * n)
    for y in 0..<m { for z in 0..<k { for x in 0..<n { c[y * n + x] += a[y * k + z] * b[z * n + x] } } }
    return c
}

@Suite struct MatrixTests {
    @Test func `sizes that fit give a matrix, and it is right`() {
        let a = Matrix<2, 3, Float>([1, 2, 3, 4, 5, 6]), b = Matrix<3, 2, Float>([7, 8, 9, 10, 11, 12])
        #expect(a * b == Matrix<2, 2, Float>([58, 64, 139, 154]))
        #expect(a.transposed.transposed == a && a.transposed[2, 1] == 6)
        let one = Matrix<100, 100, Double> { $0 == $1 ? 1 : 0 }, many = Matrix<100, 77, Double> { Double($0 * 100 + $1) }
        #expect(one * many == many)
    }
    /// Around the sizes of tiles, and where another way begins.
    @Test(arguments: [(1, 1, 1), (3, 5, 2), (7, 9, 31), (8, 8, 8), (6, 40, 16), (13, 300, 17), (31, 33, 32), (32, 1, 4000), (48, 48, 48), (65, 513, 33), (100, 100, 100), (600, 70, 40), (1, 700, 300)])
    func `every size gives what plain loops give`(_ m: Int, _ k: Int, _ n: Int) {
        func check<N: MatrixElement>(_: N.Type) {
            let a: [N] = numbers(m * k, 3), b: [N] = numbers(k * n, 11), before: [N] = numbers(m * n, 5), right = zip(before, slowly(a, b, m, k, n)).map { $0 + $1 }
            for engine in [N.bestEngine, .vectors] {
                var c = before, out = c.mutableSpan
                out.add(product: MatrixSpan(a.span, rows: m, columns: k), MatrixSpan(b.span, rows: k, columns: n), engine: engine)
                #expect(c == right, "\(N.self), \(engine)")
                // With the left one turned: as the same matrix with its rows as columns gives the same.
                let over = (0..<m * k).map { a[$0 % m * k + $0 / m] }
                var d = before, turned = d.mutableSpan
                turned.add(product: MatrixSpan(over.span, rows: k, columns: m).transposed, MatrixSpan(b.span, rows: k, columns: n), engine: engine)
                #expect(d == right, "\(N.self), \(engine), turned")
            }
        }
        check(Float.self); check(Double.self)
    }
    /// Too large for plain loops: whatever is multiplied by the product has to give what comes out if it goes through one matrix after the other.
    @Test func `large ones are right too`() {
        let m = 1040, k = 1100, n = 1030, a: [Float] = numbers(m * k, 3), b: [Float] = numbers(k * n, 11), x: [Float] = (0..<n).map { Float($0 % 2) }
        var c = [Float](repeating: 0, count: m * n), out = c.mutableSpan
        out.add(product: MatrixSpan(a.span, rows: m, columns: k), MatrixSpan(b.span, rows: k, columns: n))
        #expect(slowly(c, x, m, n, 1) == slowly(a, slowly(b, x, k, n, 1), m, k, 1))
    }
    @Test(arguments: [10, 90]) func `rows may lie further apart, and what is between them stays`(_ n: Int) {
        let a: [Float] = numbers(n * (n + 3), 1), b: [Float] = numbers(n * (n + 7), 2)
        var c = [Float](repeating: 0.5, count: n * (n + 2))
        var out = c.mutableSpan
        out.add(product: MatrixSpan(a.span, rows: n, columns: n, stride: n + 3), MatrixSpan(b.span, rows: n, columns: n, stride: n + 7), stride: n + 2)
        var isRight = true
        for y in 0..<n {
            for x in 0..<n { var s: Float = 0.5; for z in 0..<n { s += a[y * (n + 3) + z] * b[z * (n + 7) + x] }; isRight = isRight && c[y * (n + 2) + x] == s }
            isRight = isRight && c[y * (n + 2) + n] == 0.5 && c[y * (n + 2) + n + 1] == 0.5
        }
        #expect(isRight)
    }
    @Test func `rows of a matrix are a matrix`() {
        let all = Matrix<64, 40, Double> { Double($0 * 100 + $1) }, some = all.span.rows(16..<48), none = all.span.rows(64..<64)
        #expect(some.rows == 32 && some.columns == 40 && some[0, 5] == all[16, 5] && some[31, 39] == all[47, 39] && none.rows == 0)
    }
    @Test func `many tasks may use it at once`() async {
        let a: [Float] = numbers(200 * 200, 3), b: [Float] = numbers(200 * 200, 11), right = slowly(a, b, 200, 200, 200)
        await withTaskGroup(of: Bool.self) { g in
            for _ in 0..<40 {
                g.addTask {
                    var c = [Float](repeating: 0, count: 200 * 200), out = c.mutableSpan
                    out.add(product: MatrixSpan(a.span, rows: 200, columns: 200), MatrixSpan(b.span, rows: 200, columns: 200))
                    return c == right
                }
            }
            for await isRight in g { #expect(isRight) }
        }
    }
#if os(macOS)
    @Test func `a product without room stops the program`() async {
        await #expect(processExitsWith: .failure) {
            let a = [Float](repeating: 1, count: 16)
            var c = [Float](repeating: 1, count: 15), out = c.mutableSpan
            out.add(product: MatrixSpan(a.span, rows: 4, columns: 4), MatrixSpan(a.span, rows: 4, columns: 4))
        }
    }
#endif
}

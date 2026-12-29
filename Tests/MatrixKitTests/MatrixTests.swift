import MatrixKit
import Testing

/// Whole numbers, so that every way to add them up gives the same.
private func numbers(_ count: Int, _ seed: Int) -> [Float] { (0..<count).map { Float(($0 &* 7919 &+ seed) % 17 - 8) } }
private func slowly(_ a: [Float], _ b: [Float], _ m: Int, _ k: Int, _ n: Int) -> [Float] {
    var c = [Float](repeating: 0, count: m * n)
    for y in 0..<m { for z in 0..<k { for x in 0..<n { c[y * n + x] += a[y * k + z] * b[z * n + x] } } }
    return c
}

@Suite struct MatrixTests {
    @Test func `sizes that fit give a matrix, and it is right`() {
        let a = Matrix<2, 3>([1, 2, 3, 4, 5, 6]), b = Matrix<3, 2>([7, 8, 9, 10, 11, 12])
        #expect(a * b == Matrix<2, 2>([58, 64, 139, 154]))
        #expect(a.transposed.transposed == a && a.transposed[2, 1] == 6)
        let one = Matrix<100, 100> { $0 == $1 ? 1 : 0 }, many = Matrix<100, 77> { Float($0 * 100 + $1) }
        #expect(one * many == many)
    }
    /// Around the sizes of tiles, and where another way begins.
    @Test(arguments: [(1, 1, 1), (3, 5, 2), (7, 9, 31), (8, 8, 8), (6, 40, 16), (13, 300, 17), (31, 33, 32), (32, 1, 4000), (48, 48, 48), (65, 513, 33), (100, 100, 100), (600, 70, 40), (1, 700, 300)])
    func `every size gives what plain loops give`(_ m: Int, _ k: Int, _ n: Int) {
        let a = numbers(m * k, 3), b = numbers(k * n, 11)
        var c = numbers(m * n, 5)
        let before = c, right = slowly(a, b, m, k, n)
        var out = c.mutableSpan
        out.add(product: MatrixSpan(a.span, rows: m, columns: k), MatrixSpan(b.span, rows: k, columns: n))
        #expect(c == zip(before, right).map { $0 + $1 })
    }
    @Test(arguments: [10, 90]) func `rows may lie further apart, and what is between them stays`(_ n: Int) {
        let a = numbers(n * (n + 3), 1), b = numbers(n * (n + 7), 2)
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
    @Test func `many tasks may use it at once`() async {
        let a = numbers(200 * 200, 3), b = numbers(200 * 200, 11), right = slowly(a, b, 200, 200, 200)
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
    @Test func `a product without room stops the program`() async {
        await #expect(processExitsWith: .failure) {
            let a = [Float](repeating: 1, count: 16)
            var c = [Float](repeating: 1, count: 15), out = c.mutableSpan
            out.add(product: MatrixSpan(a.span, rows: 4, columns: 4), MatrixSpan(a.span, rows: 4, columns: 4))
        }
    }
    @Test(arguments: [(1, 1, 1), (7, 9, 15), (17, 33, 16), (31, 33, 17), (33, 65, 33), (96, 80, 64)])
    func `double precision matches plain loops across AMX, SME, and NEON`(_ m: Int, _ k: Int, _ n: Int) {
        let a = (0..<(m * k)).map { Double(($0 &* 7919 &+ 3) % 17 - 8) }
        let b = (0..<(k * n)).map { Double(($0 &* 7919 &+ 11) % 17 - 8) }
        var ref = [Double](repeating: 0, count: m * n)
        for y in 0..<m { for z in 0..<k { for x in 0..<n { ref[y * n + x] += a[y * k + z] * b[z * n + x] } } }

        var cAuto = [Double](repeating: 0, count: m * n), outAuto = cAuto.mutableSpan
        outAuto.add(product: DoubleMatrixSpan(a.span, rows: m, columns: k), DoubleMatrixSpan(b.span, rows: k, columns: n))
        #expect(cAuto == ref)

        var cNeon = [Double](repeating: 0, count: m * n), outNeon = cNeon.mutableSpan
        outNeon.add(product: DoubleMatrixSpan(a.span, rows: m, columns: k), DoubleMatrixSpan(b.span, rows: k, columns: n), using: .neon)
        #expect(cNeon == ref)
    }
    @Test func `row slicing and DoubleMatrix work cleanly`() {
        let a = DoubleMatrix<2, 3>([1, 2, 3, 4, 5, 6]), b = DoubleMatrix<3, 2>([7, 8, 9, 10, 11, 12])
        #expect(a * b == DoubleMatrix<2, 2>([58, 64, 139, 154]))
        let full = Matrix<64, 64> { r, c in Float((r + c) % 7) }
        let slice = full.span.rows(16..<48)
        #expect(slice.rows == 32 && slice.columns == 64 && slice[0, 5] == full[16, 5])
        #expect(MatrixAccelerator.vectorBytes >= 16)
    }
}

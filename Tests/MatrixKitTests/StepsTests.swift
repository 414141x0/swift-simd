import MatrixKit
import Testing

/// Equations solved some rows at a time, as somebody would do it who has many cores. Here only one does it, and the rows that come next are changed first.
@Suite struct StepsTests {
    static let sizes = [(1, 8), (31, 32), (64, 32), (100, 100), (150, 40), (257, 96), (600, 256)]

    @Test(arguments: sizes) func `any matrix, in steps`(_ n: Int, _ high: Int) {
        func check<N: MatrixElement>(_: N.Type) {
            let wide = n + 5, all: [N] = some(n * wide), b: [N] = some(n * 3, 2), a = MatrixSpan(all.span, rows: n, columns: n, stride: wide)
            var numbers = [N](repeating: 0, count: n * wide), parts = all, x = b, steps: [LUStep<N>] = []
            do {
                var m = MutableMatrixSpan(numbers.mutableSpan, rows: n, columns: n, stride: wide)
                m.set(to: a.transposed)
                for top in stride(from: 0, to: n, by: high) {
                    let end = min(top + high, n)
                    var step = LUStep<N>(columns: high)
                    do { var rows = m[top..<end, top..<n]; step.takeApart(&rows) }
                    #expect(!step.isSingular && step.count == end - top)
                    // The same twice: once as the step does it, and once as it says that it could be done.
                    let done = copy(m.span[top..<end, top..<n]), rows = MatrixSpan(done.span, rows: end - top, columns: n - top)
                    var others = copy(m.span[end..<n, top..<n])
                    if end < n { var below = MutableMatrixSpan(others.mutableSpan, rows: n - end, columns: n - top); change(&below, rows, step) }
                    for some in [end..<min(end + high, n), min(end + high, n)..<n] { var below = m[some, top..<n]; step.update(&below, by: rows) }
                    #expect(off(others, copy(m.span[end..<n, top..<n])) < N(n) * 40)
                    steps.append(step)
                }
                var back = MutableMatrixSpan(parts.mutableSpan, rows: n, columns: n, stride: wide)
                back.set(to: m.span.transposed)
                // The rows of what is below the diagonal are in the order of their own step. So whatever is solved for changes places on the way.
                var y = MutableMatrixSpan(x.mutableSpan, rows: n, columns: 3)
                for (k, step) in steps.enumerated() {
                    let top = k * high, end = min(top + high, n)
                    for i in 0..<step.count where step.moves[i] != i { for c in 0..<3 { let old = y[top + i, c]; y[top + i, c] = y[top + step.moves[i], c]; y[top + step.moves[i], c] = old } }
                    do { var here = y[top..<end, 0..<3]; step.solve(&here, by: back.span[top..<end, top..<end], goesDown: true) }
                    let known = copy(y.span[top..<end, 0..<3])
                    var rest = y[end..<n, 0..<3]
                    rest.subtract(product: back.span[end..<n, top..<end], MatrixSpan(known.span, rows: end - top, columns: 3))
                }
                up(&y, back.span, high) { k, y, rows in steps[k].solve(&y, by: rows[0..<y.rows, 0..<y.rows], goesDown: false) }
            }
            let most = x.reduce(0) { max($0, abs($1)) }, left = product(copy(a), x, rows: n, inner: n, columns: 3)
            #expect(zip(left, b).allSatisfy { abs($0 - $1) <= max(most, 1) * .ulpOfOne * N(n) * 8 }, "\(N.self)")
        }
        check(Float.self); check(Double.self)
    }
    @Test(arguments: sizes) func `a positive one, in steps`(_ n: Int, _ high: Int) {
        func check<N: MatrixElement>(_: N.Type) {
            let half: [N] = some(n * n), b: [N] = some(n * 3, 2)
            var all = product(half, turned(half, rows: n, columns: n), rows: n, inner: n, columns: n)
            for i in 0..<n { all[i * n + i] += 1 }
            // Nobody looks below the diagonal.
            var numbers = all, x = b, steps: [CholeskyStep<N>] = []
            for r in 0..<n { for c in 0..<r { numbers[r * n + c] = .nan } }
            do {
                var m = MutableMatrixSpan(numbers.mutableSpan, rows: n, columns: n)
                for top in stride(from: 0, to: n, by: high) {
                    let end = min(top + high, n), middle = min(end + high, n)
                    var step = CholeskyStep<N>(rows: high)
                    do { var rows = m[top..<end, top..<n]; let isPositive = step.takeApart(&rows); #expect(isPositive) }
                    let done = copy(m.span[top..<end, top..<n]), rows = MatrixSpan(done.span, rows: end - top, columns: n - top)
                    do { var below = m[end..<middle, top..<n]; step.update(&below, by: rows) }
                    do { var below = m[middle..<n, top..<n]; step.update(&below, by: rows, after: middle - end) }
                    steps.append(step)
                }
                var y = MutableMatrixSpan(x.mutableSpan, rows: n, columns: 3)
                for (k, step) in steps.enumerated() {
                    let top = k * high, end = min(top + high, n), known = copy(y.span[0..<top, 0..<3])
                    var here = y[top..<end, 0..<3]
                    here.subtract(product: m.span[0..<top, top..<end].transposed, MatrixSpan(known.span, rows: top, columns: 3))
                    step.solve(&here, by: m.span[top..<end, top..<n], goesDown: true)
                }
                up(&y, m.span, high) { k, y, rows in steps[k].solve(&y, by: rows, goesDown: false) }
            }
            var whole = b
            guard let root = Cholesky(MatrixSpan(all.span, rows: n, columns: n)) else { Issue.record("It is positive"); return }
            do { var all = whole.mutableSpan; root.solve(&all) }
            #expect(off(x, whole) < N(n * n) * 20 + 100)
        }
        check(Float.self); check(Double.self)
    }
    @Test func `what isn't positive, and what has no solution`() {
        var step = CholeskyStep<Float>(rows: 40), numbers = [Float](repeating: 0, count: 40 * 50)
        for i in 0..<40 { numbers[i * 50 + i] = i == 33 ? -1 : 1 }
        do { var rows = MutableMatrixSpan(numbers.mutableSpan, rows: 40, columns: 50); let isPositive = step.takeApart(&rows); #expect(!isPositive) }
        var other = LUStep<Double>(columns: 3), same: [Double] = [1, 2, 4, 2, 4, 8, 0, 1, 1]
        do { var rows = MutableMatrixSpan(same.mutableSpan, rows: 3, columns: 3); other.takeApart(&rows) }
        #expect(other.isSingular)
    }

    /// What a step says about other columns, done without it. They are rows here.
    private func change<N: MatrixElement>(_ others: inout MutableMatrixSpan<N>, _ rows: MatrixSpan<N>, _ step: LUStep<N>) {
        let n = rows.rows, undo = step.undo(rows)
        for r in 0..<others.rows { for k in 0..<n where step.moves[k] != k { let old = others[r, k]; others[r, k] = others[r, step.moves[k]]; others[r, step.moves[k]] = old } }
        var upper = [N](repeating: 0, count: others.rows * n), back = upper
        do {
            var all = MutableMatrixSpan(upper.mutableSpan, rows: n, columns: others.rows), turned = MutableMatrixSpan(back.mutableSpan, rows: n, columns: others.rows)
            turned.set(to: others.span[0..<others.rows, 0..<n].transposed)
            all.add(product: MatrixSpan(undo.span, rows: n, columns: n), turned.span)
            do { var first = others[0..., ..<n]; first.set(to: all.span.transposed) }
        }
        var rest = others[0..., n...]
        rest.subtract(product: MatrixSpan(upper.span, rows: n, columns: rest.rows).transposed, rows[0..<n, n..<rows.columns])
    }
    /// The way from the last row to the first, which is the same for both.
    private func up<N: MatrixElement>(_ x: inout MutableMatrixSpan<N>, _ m: MatrixSpan<N>, _ high: Int, _ step: (Int, inout MutableMatrixSpan<N>, MatrixSpan<N>) -> Void) {
        for top in stride(from: 0, to: m.rows, by: high).reversed() {
            let end = min(top + high, m.rows), known = copy(x.span[end..., 0...])
            var here = x[top..<end, 0...]
            here.subtract(product: m[top..<end, end..<m.rows], MatrixSpan(known.span, rows: m.rows - end, columns: here.columns))
            step(top / high, &here, m[top..<end, top..<m.rows])
        }
    }
}

/// Its numbers, one row right after another.
private func copy<N: MatrixElement>(_ a: MatrixSpan<N>) -> [N] { [N](capacity: a.rows * a.columns) { out in for r in 0..<a.rows { for c in 0..<a.columns { out.append(a[r, c]) } } } }

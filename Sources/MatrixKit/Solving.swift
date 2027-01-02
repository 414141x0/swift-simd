// MatrixKit/Solving.swift
// Equations: what has to be multiplied by a matrix to get what is known.

/// A square matrix as a product of two triangles, and with that the way to solve equations with it.
///
///     let parts = LU(a.span)
///     var x = b                                          // a · x = b, for one column or for many
///     if !parts.isSingular { var all = x.mutableSpan; parts.solve(&all) }
///
/// Rows change places on the way, so that nothing is divided by a small number if there is a larger one. If the matrix is symmetric and positive, ``Cholesky`` takes half of the time.
public struct LU<Element: MatrixElement>: Sendable {
    public let size: Int
    /// Below the diagonal the lower triangle, which has ones on it, and from there on the upper one.
    private let parts: [Element]
    /// Which row of the matrix has become which.
    private let order: [Int], isOdd: Bool
    /// Whether some row follows from the others, so that there isn't one solution.
    public let isSingular: Bool

    public init(_ a: MatrixSpan<Element>) {
        precondition(a.rows == a.columns, "Only as many equations as unknowns have one solution")
        size = a.rows
        let all = Element._lu(a)
        (parts, order, isOdd, isSingular) = (all.parts, all.order, all.isOdd, !all.isWhole)
    }
    /// How much larger the matrix makes a volume, and with which sign.
    public var determinant: Element { var all: Element = isOdd ? -1 : 1; for i in 0..<size { all *= parts[i * size + i] }; return all }
    /// Puts `x` into the place of `b`, where the matrix times `x` is `b`.
    /// - Parameter b: One row after another, as many as the matrix has, each with so many numbers as there are equations to solve at once.
    public func solve(_ b: inout MutableSpan<Element>) {
        precondition(!isSingular, "There isn't one solution")
        precondition(size == 0 || b.count % size == 0, "There is a row for each row of the matrix")
        if size == 0 || b.count == 0 { return }
        Element._solve(parts, size, &b, b.count / size, after: order, [_Triangle(isLower: true, hasOnes: true), _Triangle(isLower: false)])
    }
    /// One row after another.
    public var inverse: [Element] {
        var all = [Element](repeating: 0, count: size * size)
        for i in 0..<size { all[i * size + i] = 1 }
        var span = all.mutableSpan
        solve(&span)
        return all
    }
}

/// A symmetric matrix as a product of a triangle and the same one turned. There is one only if the matrix is positive: whatever it is multiplied by from both sides, the result isn't negative.
public struct Cholesky<Element: MatrixElement>: Sendable {
    public let size: Int
    /// The triangle, one row after another. Above its diagonal are zeros.
    public let lower: [Element]
    /// - Parameter a: Only what is on the diagonal and below it is looked at. If the matrix isn't positive, this gives nil.
    public init?(_ a: MatrixSpan<Element>) {
        precondition(a.rows == a.columns, "A symmetric matrix has as many rows as columns")
        size = a.rows
        guard let all = Element._cholesky(a) else { return nil }
        lower = all
    }
    public var determinant: Element { var all: Element = 1; for i in 0..<size { all *= lower[i * size + i] }; return all * all }
    /// Puts `x` into the place of `b`, where the matrix times `x` is `b`.
    public func solve(_ b: inout MutableSpan<Element>) {
        precondition(size == 0 || b.count % size == 0, "There is a row for each row of the matrix")
        if size == 0 || b.count == 0 { return }
        Element._solve(lower, size, &b, b.count / size, after: nil, [_Triangle(isLower: true), _Triangle(isLower: true, isTurned: true)])
    }
}

extension Matrix where rows == columns {
    /// What the matrix has to be multiplied by to get one with nothing but ones on its diagonal. Nil if there is nothing.
    public var inverse: Matrix? { let parts = LU(span); return parts.isSingular ? nil : Matrix(parts.inverse) }
    public var determinant: Element { LU(span).determinant }
    /// What the matrix has to be multiplied by to get `b`, or nil if it isn't one thing.
    ///
    ///     let x = a.solution(for: b)          // a * x == b, more or less
    public func solution<let n: Int>(for b: Matrix<rows, n, Element>) -> Matrix<rows, n, Element>? {
        let parts = LU(span)
        if parts.isSingular { return nil }
        var x = b.values, all = x.mutableSpan
        parts.solve(&all)
        return Matrix<rows, n, Element>(x)
    }
}

/// Which half of a square matrix belongs to a triangle, and how it is meant. Only ``MatrixElement`` needs it.
public struct _Triangle: Sendable {
    var isLower: Bool
    /// Whether its rows are taken for columns.
    var isTurned = false
    /// Whether there are ones on the diagonal, and not what is written there.
    var hasOnes = false
    /// Whether the first row has one unknown, and not the last one. A turned lower triangle is an upper one.
    var goesDown: Bool { isLower != isTurned }
}

/// So few rows are done one by one. All larger matrices are halved, and what one half does to the other is a product: that is where the time goes, and nothing is faster.
private var few: Int { 32 }
private func half(_ n: Int, _ few: Int) -> Int { (n / 2 + few - 1) / few * few }

extension TiledElement {
    static func lu(_ a: MatrixSpan<Self>) -> (parts: [Self], order: [Int], isOdd: Bool, isWhole: Bool) {
        let n = a.rows
        var parts = a.numbers(), order = Array(0..<n), isOdd = false, isWhole = true, all = parts.mutableSpan
        /// Does `wide` columns from a place on the diagonal on, and all rows below it. Rows change places as a whole.
        func columns(_ all: inout MutableSpan<Self>, _ from: Int, _ wide: Int) {
            let high = n - from
            if wide > few / 2 {
                let first = half(wide, few / 2), rest = wide - first, at = from * n + from
                columns(&all, from, first)
                var right = all.span.copied(at: at + first, rows: first, columns: rest, stride: n)
                do { var b = right.mutableSpan; solve(all.span.extracting(droppingFirst: at), n, 0..<first, &b, rest, _Triangle(isLower: true, hasOnes: true)) }
                all.put(right.span, at: at + first, rows: first, columns: rest, stride: n)
                all.add(product: all.span.copied(at: at + first * n, rows: high - first, columns: first, stride: n, times: -1), right, rows: high - first, inner: first, columns: rest, at: at + first * n + first, stride: n)
                return columns(&all, from + first, rest)
            }
            // Columns as rows, so that they follow each other.
            var some = all.span.copied(at: from * n + from, rows: high, columns: wide, stride: n, turned: true), p = some.mutableSpan
            for k in 0..<wide {
                var best = k, most = abs(p[k * high + k])
                for r in k + 1..<max(high, k + 1) { let x = abs(p[k * high + r]); if x > most { best = r; most = x } }
                if best != k {
                    for c in 0..<wide { p.swapAt(c * high + k, c * high + best) }
                    all.exchange((from + k) * n, (from + best) * n, n); order.swapAt(from + k, from + best); isOdd.toggle()
                }
                let top = p[k * high + k]
                if top == 0 || !top.isFinite { isWhole = false; continue }
                for r in k + 1..<max(high, k + 1) { p[k * high + r] /= top }
                for c in k + 1..<max(wide, k + 1) { p.add(-p[c * high + k], times: k * high + k + 1, to: c * high + k + 1, high - k - 1) }
            }
            all.put(p.span, at: from * n + from, rows: high, columns: wide, stride: n, turned: true)
        }
        if n > 0 { columns(&all, 0, n) }
        return (parts, order, isOdd, isWhole)
    }
    static func cholesky(_ a: MatrixSpan<Self>) -> [Self]? {
        let n = a.rows
        var root = a.numbers(), all = root.mutableSpan
        func isPositive(_ all: inout MutableSpan<Self>, _ from: Int, _ count: Int) -> Bool {
            let at = from * n + from
            if count > few {
                let first = half(count, few), rest = count - first, below = at + first * n
                guard isPositive(&all, from, first) else { return false }
                var turned = all.span.copied(at: below, rows: rest, columns: first, stride: n, turned: true)
                do { var b = turned.mutableSpan; solve(all.span.extracting(droppingFirst: at), n, 0..<first, &b, rest, _Triangle(isLower: true)) }
                all.put(turned.span, at: below, rows: rest, columns: first, stride: n, turned: true)
                all.add(product: turned.span.copied(rows: first, columns: rest, stride: rest, turned: true, times: -1), turned, rows: rest, inner: first, columns: rest, at: below + first, stride: n)
                return isPositive(&all, from + first, rest)
            }
            for r in 0..<count {
                let row = at + r * n
                for c in 0..<r { all[row + c] = (all[row + c] - all.span.product(row, at + c * n, c)) / all[at + c * n + c] }
                let left = all[row + r] - all.span.product(row, row, r)
                if !(left > 0) { return false }
                all[row + r] = left.squareRoot()
            }
            return true
        }
        guard isPositive(&all, 0, n) else { return nil }
        for r in 0..<n { for c in r + 1..<max(n, r + 1) { all[r * n + c] = 0 } }
        return root
    }
    /// Puts rows into another order, and solves with some triangles, one after the other.
    static func solve(_ t: [Self], _ n: Int, _ b: inout MutableSpan<Self>, _ columns: Int, after order: [Int]?, _ triangles: [_Triangle]) {
        if let order { let old = b.span.copied(rows: n, columns: columns, stride: columns); for (to, from) in order.enumerated() where to != from { b.put(old.span.extracting(from * columns..<(from + 1) * columns), at: to * columns, rows: 1, columns: columns, stride: columns) } }
        for triangle in triangles { solve(t.span, n, 0..<n, &b, columns, triangle) }
    }
    /// Solves some equations with a triangle. The others don't matter for them.
    private static func solve(_ t: Span<Self>, _ n: Int, _ rows: Range<Int>, _ b: inout MutableSpan<Self>, _ columns: Int, _ triangle: _Triangle) {
        let goesDown = triangle.goesDown, isTurned = triangle.isTurned, count = rows.count, from = rows.lowerBound
        if columns == 1 {
            for i in 0..<count {
                let r = goesDown ? from + i : rows.upperBound - 1 - i, known = goesDown ? from..<r : r + 1..<rows.upperBound
                if !isTurned { b[r] -= t.product(r * n + known.lowerBound, of: b.span.extracting(known)) }
                if !triangle.hasOnes { b[r] /= t[r * n + r] }
                if isTurned { let others = goesDown ? r + 1..<rows.upperBound : from..<r; b.add(-b[r], times: t.extracting(r * n + others.lowerBound..<r * n + others.upperBound), to: others.lowerBound) }
            }
            return
        }
        if count > few {
            let middle = from + half(count, few), first = goesDown ? from..<middle : middle..<rows.upperBound, second = goesDown ? middle..<rows.upperBound : from..<middle
            solve(t, n, first, &b, columns, triangle)
            let shares = isTurned ? t.copied(at: first.lowerBound * n + second.lowerBound, rows: first.count, columns: second.count, stride: n, turned: true, times: -1)
                : t.copied(at: second.lowerBound * n + first.lowerBound, rows: second.count, columns: first.count, stride: n, times: -1)
            b.add(product: shares, b.span.copied(at: first.lowerBound * columns, rows: first.count, columns: columns, stride: columns), rows: second.count, inner: first.count, columns: columns, at: second.lowerBound * columns, stride: columns)
            return solve(t, n, second, &b, columns, triangle)
        }
        func at(_ r: Int, _ c: Int) -> Self { isTurned ? t[(from + c) * n + from + r] : t[(from + r) * n + from + c] }
        /// The same for any rows, one after the other.
        func rowByRow(_ x: inout MutableSpan<Self>, _ start: Int, _ columns: Int) {
            for i in 0..<count {
                let r = goesDown ? i : count - 1 - i
                for c in goesDown ? 0..<r : r + 1..<count { x.add(-at(r, c), times: start + c * columns, to: start + r * columns, columns) }
                if !triangle.hasOnes { let top = at(r, r); for c in 0..<columns { x[start + r * columns + c] /= top } }
            }
        }
        if columns < 2 * count { return rowByRow(&b, from * columns, columns) }
        // For many columns it is quicker to find out what undoes the triangle, and to multiply by that.
        var inverse = [Self](repeating: 0, count: count * count)
        for i in 0..<count { inverse[i * count + i] = 1 }
        do { var all = inverse.mutableSpan; rowByRow(&all, 0, count) }
        let old = b.span.copied(at: from * columns, rows: count, columns: columns, stride: columns)
        for i in from * columns..<rows.upperBound * columns { b[i] = 0 }
        b.add(product: inverse, old, rows: count, inner: count, columns: columns, at: from * columns, stride: columns)
    }
}

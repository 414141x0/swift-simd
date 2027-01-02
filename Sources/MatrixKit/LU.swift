// MatrixKit/LU.swift
// Equations of any kind: what has to be multiplied by a matrix to get what is known.

/// A square matrix as a product of two triangles, and with that the way to solve equations with it.
///
///     let parts = LU(a.span)
///     var x = b                                          // a · x = b, for one column or for many
///     if !parts.isSingular { var all = x.mutableSpan; parts.solve(&all) }
///
/// Rows change places on the way, so that nothing is divided by a small number if there is a larger one. If the matrix is symmetric and positive, ``Cholesky`` takes half of the time.
public struct LU<Element: MatrixElement>: Sendable {
    public var size: Int { triangles.size }
    fileprivate var triangles: Triangles<Element>
    /// Which row of the matrix has become which.
    fileprivate var order: [Int], isOdd = false
    /// Whether some row follows from the others, so that there isn't one solution.
    public fileprivate(set) var isSingular = false
    /// To work in: the columns that are being done, as rows, and the one that is just being made.
    fileprivate var panel: Room<Element>, work: Room<Element>

    public init(_ a: MatrixSpan<Element>) {
        triangles = Triangles(size: a.rows, hasOnes: true)
        order = Array(0..<a.rows)
        panel = Room(a.rows > 64 ? min(a.rows, Self.wide) * Room<Element>.stride(a.rows) : 0)
        work = Room(a.rows > Self.wide ? Self.room(Self.wide, of: a.rows) : 0)
        update(a)
    }
    /// Takes another matrix of the same size apart, without any new memory.
    ///
    ///     for step in steps { parts.update(step.span); parts.solve(&x) }
    public mutating func update(_ a: MatrixSpan<Element>) {
        precondition(a.rows == a.columns, "Only as many equations as unknowns have one solution")
        precondition(a.rows == size, "The matrix has another size")
        if size > 0 { Element._takeApart(a, into: &self) }
    }
    /// How much larger the matrix makes a volume, and with which sign.
    public var determinant: Element { (0..<size).reduce(isOdd ? -1 : 1) { $0 * triangles.diagonal($1) } }
    /// Puts `x` into the place of `b`, where the matrix times `x` is `b`.
    /// - Parameter b: One row after another, as many as the matrix has, each with so many numbers as there are equations to solve at once.
    public func solve(_ b: inout MutableSpan<Element>) {
        precondition(!isSingular, "There isn't one solution")
        precondition(size == 0 || b.count % size == 0, "There is a row for each row of the matrix")
        if size > 0 && b.count > 0 { Element._solve(self, &b) }
    }
    /// One row after another.
    public var inverse: [Element] {
        var all = [Element](repeating: 0, count: size * size)
        for i in 0..<size { all[i * size + i] = 1 }
        var span = all.mutableSpan
        solve(&span)
        return all
    }
    /// So many columns are done before the rest hears of it.
    private static var wide: Int { 128 }
    /// What `columns` needs to work in for so many of them, with so many numbers each: one of them, or the square in which the left half meets the right one.
    static func room(_ columns: Int, of count: Int) -> Int { max(count, Triangles<Element>.half(columns) * Self.apart(columns)) }
    private static func apart(_ columns: Int) -> Int { max(64, Room<Element>.stride(Triangles<Element>.half(columns))) }
}

extension LU where Element: TiledElement {
    func solveAll(_ b: inout MutableSpan<Element>) {
        let x = Part(rows: size, columns: b.count / size, stride: b.count / size)
        let old = b.span.copied(x), from = MatrixSpan(old.span, rows: x.rows, columns: x.columns)
        for (to, row) in order.enumerated() where to != row { b.put(from[row..<row + 1, 0..<x.columns], to: x[to..<to + 1, 0..<x.columns]) }
        triangles.solve(&b, x)
    }
    /// Some columns are done by themselves, turned, so that what belongs together lies together. Then what they do to all others is one product, and that is where the time goes.
    mutating func takeApart(_ a: MatrixSpan<Element>) {
        typealias T = Triangles<Element>
        let n = size, whole = triangles.whole
        var a0 = triangles.all.taken(), a1 = triangles.down.taken(), a2 = triangles.up.taken(), a3 = panel.taken(), a4 = self.work.taken()
        defer { (triangles.all, triangles.down, triangles.up, panel, self.work) = (a0, a1, a2, a3, a4) }
        var all = a0.mutableSpan, down = a1.mutableSpan, up = a2.mutableSpan, rows = a3.mutableSpan, work = a4.mutableSpan
        var moves = InlineArray<128, Int>(repeating: 0)
        isOdd = false; isSingular = false
        for i in 0..<n { order[i] = i }
        all.put(a, to: whole)
        if n <= Self.wide {
            // So few rows are quicker as they are.
            for start in stride(from: 0, to: n, by: 64) {
                let end = min(start + 64, n), part = start..<end, rest = end..<n
                if !all.eliminate(part, of: n, stride: whole.stride, &moves) { isSingular = true }
                if end == n { break }
                let turned = Part(rows: end - start, columns: n - end, stride: 64)
                rows.turn(MatrixSpan(all.span, whole[rest, part]), to: turned)
                all.add(turned: MatrixSpan(rows.span, turned), whole[part, rest], to: whole[rest, rest], .minus)
            }
            for k in 0..<n where moves[k] != k { order.swapAt(k, moves[k]); isOdd.toggle() }
            all.turnOver(whole)
            if n > T.side { for from in stride(from: 0, to: n, by: T.side) { Self.undo(all.span, whole, from..<min(from + T.side, n), &down, &up) } }
            return
        }
        for start in stride(from: 0, to: n, by: Self.wide) {
            let end = min(start + Self.wide, n), wide = end - start, high = n - start, here = Part(rows: wide, columns: high, stride: whole.stride)
            rows.turn(MatrixSpan(all.span, whole[start..<n, start..<end]), to: here)
            do {
                var down = down._mutatingExtracting(droppingFirst: start * T.side), up = up._mutatingExtracting(droppingFirst: start * T.side)
                var moves = moves.mutableSpan
                if !Self.columns(&rows, here, 0..<wide, &down, &up, &work, &moves) { isSingular = true }
            }
            var places = InlineArray<256, Int>(repeating: 0), count = 0
            for k in 0..<wide where moves[k] != k {
                order.swapAt(start + k, start + moves[k]); isOdd.toggle()
                places[count] = whole[start + k, 0]; places[count + 1] = whole[start + moves[k], 0]; count += 2
            }
            all.exchange(places.span.extracting(first: count), start)
            for i in 0..<count { places[i] += end }
            all.exchange(places.span.extracting(first: count), n - end)
            all.turn(MatrixSpan(rows.span, here), to: whole[start..<n, start..<end])
            if end == n { break }
            let right = whole[start..<end, end..<n]
            all.solve(MatrixSpan(rows.span, here), 0..<wide, right, down.span.extracting(droppingFirst: start * T.side))
            all.add(turned: MatrixSpan(rows.span, here[0..<wide, wide..<high]), right, to: whole[end..<n, end..<n], .minus)
        }
        all.turnOver(whole)
    }
    /// Takes columns apart that lie here as rows.
    /// - Parameters:
    ///   - down, up: Get what undoes the squares of both triangles, turned.
    ///   - moves: Gets for each column which row takes the place of which.
    /// - Returns: Whether there was something to divide by in each.
    static func columns(_ p: inout MutableSpan<Element>, _ here: Part, _ part: Range<Int>, _ down: inout MutableSpan<Element>, _ up: inout MutableSpan<Element>,
                        _ work: inout MutableSpan<Element>, _ moves: inout MutableSpan<Int>) -> Bool {
        typealias T = Triangles<Element>
        let high = here.columns, from = part.lowerBound
        if part.count > 16 {
            let middle = from + (part.count > T.side ? T.half(part.count) : 16), left = from..<middle, right = middle..<part.upperBound
            let isFirst = columns(&p, here, left, &down, &up, &work, &moves)
            move(&p, here, right, left, moves.span)
            // What the columns on the left do to those on the right: first to their upper rows, where each row needs the ones above. Those are rows in this place, and columns in the other one.
            let above = Part(rows: left.count, columns: right.count, stride: Self.apart(part.count))
            work.turn(MatrixSpan(p.span, here[right, left]), to: above)
            if left.count > 16 { work.solve(MatrixSpan(p.span, here), left, above, down.span) } else {
                for r in 1..<left.count {
                    let known = InlineArray<16, Element> { $0 < r ? p[here[from + $0, from + r]] : 0 }
                    for k in 0..<r { work.add(-known[k], times: above[k, 0], to: above[r, 0], right.count) }
                }
            }
            p.turn(MatrixSpan(work.span, above), to: here[right, left])
            p.add(turned: MatrixSpan(work.span, above), here[left, middle..<high], to: here[right, middle..<high], .minus)
            let isSecond = columns(&p, here, right, &down, &up, &work, &moves)
            move(&p, here, left, right, moves.span)
            if part.count <= T.side { undo(p.span, here, part, &down, &up) }
            return isFirst && isSecond
        }
        var isWhole = true
        for k in part {
            // What the columns before do to this one. The first rows need what comes out for the ones above.
            for j in from + 1..<max(k, from + 1) { p[here[k, j]] -= p.span.product(here[k, from], everyFirst: here[from, j], here.stride, j - from) }
            // The rest of the column is made in a place of its own.
            let known = InlineArray<16, Element> { from + $0 < k ? p[here[k, from + $0]] : 0 }, count = high - k
            work.put(1, times: p.span.extracting(here[k, k]..<here[k, high]))
            work.addByCore(known.span.extracting(first: k - from), times: MatrixSpan(p.span, here[from..<k, k..<high]), .minus)
            let best = work.span.largest(0, count), top = work[best]
            moves[k] = k + best
            if best != 0 { work.swapAt(0, best); for c in part { p.swapAt(here[c, k], here[c, k + best]) } }
            if top == 0 || !top.isFinite { isWhole = false }
            // One divided by a very small number would be too large.
            if abs(top) > .leastNormalMagnitude * 4 { p.put(1 / top, times: work.span.extracting(first: count), to: here[k, k]) } else { for r in 0..<count { p[here[k, k + r]] = top == 0 ? work[r] : work[r] / top } }
            p[here[k, k]] = top
        }
        if part.count <= 16 && from % T.side == 0 && part.upperBound == here.rows { undo(p.span, here, part, &down, &up) }
        return isWhole
    }
    /// Rows change places in some other columns as well.
    private static func move(_ p: inout MutableSpan<Element>, _ here: Part, _ columns: Range<Int>, _ rows: Range<Int>, _ moves: Span<Int>) {
        for some in stride(from: rows.lowerBound, to: rows.upperBound, by: 64) {
            var from = InlineArray<64, Int>(repeating: 0), to = from, count = 0
            for k in some..<min(some + 64, rows.upperBound) where moves[k] != k { from[count] = k; to[count] = moves[k]; count += 1 }
            for c in columns {
                var column = p._mutatingExtracting(here.row(c))
                for i in 0..<count { column.swapAt(from[i], to[i]) }
            }
        }
    }
    private static func undo(_ p: Span<Element>, _ here: Part, _ part: Range<Int>, _ down: inout MutableSpan<Element>, _ up: inout MutableSpan<Element>) {
        let square = MatrixSpan(p, here[both: part]), to = Triangles<Element>.square(part)
        down.undo(square, to, isUpper: true, hasOnes: true)
        up.undo(square, to, isUpper: false, hasOnes: false)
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

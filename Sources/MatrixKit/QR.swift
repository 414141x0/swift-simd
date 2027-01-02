// MatrixKit/QR.swift
// What comes closest, if there are more equations than unknowns.

/// A matrix as a product of directions that are at right angles, and a triangle.
///
///     let parts = QR(points.span)                        // 1000 points, 3 unknowns
///     let best = parts.leastSquares(heights)             // what comes closest
///
/// The directions themselves are only made by ``makeDirections()``. Nothing else needs them, and they take as long as everything else here.
public struct QR<Element: MatrixElement>: Sendable {
    public let rows: Int, columns: Int
    /// The triangle: a row for each direction, and the columns of the matrix.
    public fileprivate(set) var upper: [Element]
    /// The mirrors that make a triangle of the matrix, one after the other: as many numbers as the matrix has rows, and zeros where one hasn't begun.
    fileprivate var mirrors: Room<Element>, shares: [Element]
    fileprivate var tool: Mirrors<Element>
    /// To work in.
    fileprivate var work: Room<Element>

    public init(_ a: MatrixSpan<Element>) { self.init(rows: a.rows, columns: a.columns); update(a) }
    init(rows: Int, columns: Int) {
        (self.rows, self.columns) = (rows, columns)
        let few = min(rows, columns)
        upper = [Element](repeating: 0, count: few * columns)
        mirrors = Room(few * Room<Element>.stride(rows))
        shares = [Element](repeating: 0, count: few)
        tool = Mirrors(length: rows, width: max(few, columns))
        work = Room(rows * Room<Element>.stride(columns))
    }
    /// Takes another matrix of the same size apart, without any new memory.
    public mutating func update(_ a: MatrixSpan<Element>) {
        precondition(a.rows == rows && a.columns == columns, "The matrix has another size")
        if rows > 0 && columns > 0 { Element._takeApart(a, into: &self) }
    }
    /// As many directions as there are rows or columns, whichever are fewer: each one has as many numbers as the matrix has rows, and they follow each other.
    public func makeDirections() -> [Element] { rows == 0 || columns == 0 ? [] : Element._directions(self) }
    /// The `x` for which the matrix times `x` is as close to `b` as can be. Nil if there isn't a single one.
    public func leastSquares(_ b: [Element]) -> [Element]? {
        precondition(b.count == rows, "There is a number for each row")
        guard rows >= columns else { return nil }
        if columns == 0 { return [] }
        let most = (0..<columns).reduce(0) { max($0, abs(upper[$1 * columns + $1])) }
        guard (0..<columns).allSatisfy({ abs(upper[$0 * columns + $0]) > most * .ulpOfOne * Element(rows) }) else { return nil }
        var x = b, all = x.mutableSpan
        Element._mirror(&all, self)
        for r in (0..<columns).reversed() {
            for c in r + 1..<max(columns, r + 1) { all[r] -= upper[r * columns + c] * all[c] }
            all[r] /= upper[r * columns + r]
        }
        return Array(x.prefix(columns))
    }
}

extension QR where Element: TiledElement {
    private var few: Int { shares.count }
    private func mirrors(_ some: Range<Int>, of few: Int) -> Part { Part(rows: few, columns: rows, stride: Room<Element>.stride(rows))[some, some.lowerBound..<rows] }

    mutating func takeApart(_ a: MatrixSpan<Element>) {
        let m = rows, n = columns, few = few, all = Part(rows: m, columns: n, stride: Room<Element>.stride(n)), scale = a.scale(), together = Mirrors<Element>.together
        if scale.isNaN { for i in upper.indices { upper[i] = .nan }; for i in shares.indices { shares[i] = .nan }; return }
        var ours = work.taken(), rows = mirrors.taken(), triangle: [Element] = [], parts: [Element] = []
        swap(&upper, &triangle); swap(&shares, &parts)
        defer { (work, mirrors, upper, shares) = (ours, rows, triangle, parts) }
        var x = ours.mutableSpan, v = rows.mutableSpan, r = triangle.mutableSpan, shares = parts.mutableSpan
        x.put(a, to: all)
        if scale != 1 { for i in 0..<m { x.scale(all.row(i), by: 1 / scale) } }
        for start in stride(from: 0, to: few, by: together) {
            let end = min(start + together, few), here = mirrors(start..<end, of: few)
            for from in stride(from: start, to: end, by: Mirrors<Element>.few) {
                let to = min(from + Mirrors<Element>.few, end), some = mirrors(from..<to, of: few)
                v.turn(MatrixSpan(x.span, all[from..<m, from..<to]), to: some)
                tool.makeTriangle(&v, some, &r, Part(at: from * n + from, rows: to - from, columns: to - from, stride: n), shares: &shares, from: from)
                if to == end { break }
                // The other columns of these need to know at once.
                let next = all[from..<m, to..<end]
                tool.take(MatrixSpan(v.span, some), shares.span.extracting(from..<to))
                tool.reflect(&x, next, rows: MatrixSpan(v.span, some), isBackward: false)
                r.put(MatrixSpan(x.span, next[0..<to - from, 0..<end - to]), to: Part(at: from * n + to, rows: to - from, columns: end - to, stride: n))
            }
            if end < n {
                let rest = all[start..<m, end..<n]
                tool.take(MatrixSpan(v.span, here), shares.span.extracting(start..<end))
                tool.reflect(&x, rest, rows: MatrixSpan(v.span, here), isBackward: false)
                r.put(MatrixSpan(x.span, rest[0..<end - start, 0..<n - end]), to: Part(at: start * n + end, rows: end - start, columns: n - end, stride: n))
            }
        }
        if scale != 1 { r.scale(0..<r.count, by: scale) }
    }
    private var whole: MatrixSpan<Element> { @_lifetime(borrow self) get { MatrixSpan(mirrors.span, mirrors(0..<few, of: few)) } }
    func directions() -> [Element] {
        let all = Part(rows: rows, columns: few, stride: Room<Element>.stride(few))
        var room = Room<Element>(rows * all.stride), parts = self, q = [Element](repeating: 0, count: few * rows)
        do { var x = room.mutableSpan; for i in 0..<few { x[all[i, i]] = 1 }; parts.layAlong(&x, all, isGrowing: true) }
        var out = q.mutableSpan
        out.turn(MatrixSpan(room.span, all), to: Part(rows: few, columns: rows, stride: rows))
        return q
    }
    /// Turns columns so that what was along the first rows is along the first directions.
    mutating func layAlong(_ x: inout MutableSpan<Element>, _ part: Part, isGrowing: Bool) {
        var tool = tool
        tool.reflect(&x, part, all: whole, shares.span, from: 0, isBackward: true, isGrowing: isGrowing)
    }
    /// Does to a column what was done to those of the matrix.
    func mirror(_ b: inout MutableSpan<Element>) {
        var tool = tool
        tool.reflect(&b, Part(rows: rows, columns: 1, stride: 1), all: whole, shares.span, from: 0, isBackward: false)
    }
}

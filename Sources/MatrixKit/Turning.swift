// MatrixKit/Turning.swift
// Matrices taken apart into directions and lengths. All of it turns rows, which changes no length and so makes no error larger.

/// A matrix as a product of directions that are at right angles, and a triangle.
///
///     let parts = QR(points.span)                        // 1000 points, 3 unknowns
///     let best = parts.leastSquares(heights)             // what comes closest
public struct QR<Element: MatrixElement>: Sendable {
    public let rows: Int, columns: Int
    /// As many directions as there are rows or columns, whichever are fewer: each one has as many numbers as the matrix has rows, and they follow each other.
    public let directions: [Element]
    /// The triangle: a row for each direction, and the columns of the matrix.
    public let upper: [Element]

    public init(_ a: MatrixSpan<Element>) { (rows, columns) = (a.rows, a.columns); (directions, upper) = Element._qr(a) }
    /// The `x` for which the matrix times `x` is as close to `b` as can be. Nil if there isn't a single one.
    public func leastSquares(_ b: [Element]) -> [Element]? {
        precondition(b.count == rows, "There is a number for each row")
        guard rows >= columns else { return nil }
        let most = (0..<columns).map { abs(upper[$0 * columns + $0]) }.max() ?? 0
        guard (0..<columns).allSatisfy({ abs(upper[$0 * columns + $0]) > most * .ulpOfOne * Element(rows) }) else { return nil }
        var x = [Element](repeating: 0, count: columns), all = x.mutableSpan
        all.add(product: MatrixSpan(directions.span, rows: columns, columns: rows), MatrixSpan(b.span, rows: rows, columns: 1))
        Element._solve(upper, columns, &all, 1, after: nil, [_Triangle(isLower: false)])
        return x
    }
}
/// What a symmetric matrix does: it stretches some directions, which are at right angles, and turns nothing.
///
///     let axes = Axes(covariance.span)
///     axes.values.last                                   // how long the longest one is
public struct Axes<Element: MatrixElement>: Sendable {
    /// How much each direction is stretched, from the least to the most.
    public let values: [Element]
    /// The directions, one after the other.
    public let directions: [Element]
    /// - Parameter a: Only what is on the diagonal and below it is looked at.
    public init(_ a: MatrixSpan<Element>) {
        precondition(a.rows == a.columns, "A symmetric matrix has as many rows as columns")
        (values, directions) = Element._axes(a)
    }
    /// The directions that belong to `values[i]`.
    public subscript(i: Int) -> ArraySlice<Element> { directions[i * values.count..<(i + 1) * values.count] }
}
/// What any matrix does: it takes directions that are at right angles, stretches them, and lays them along others that are so too. That is its singular value decomposition.
public struct Stretching<Element: MatrixElement>: Sendable {
    /// How much, from the most to the least. There are as many as there are rows or columns, whichever are fewer.
    public let values: [Element]
    /// Where it lays each: as many numbers as the matrix has rows.
    public let to: [Element]
    /// Which directions it takes: as many numbers as the matrix has columns.
    public let from: [Element]
    public init(_ a: MatrixSpan<Element>) {
        (values, to, from) = Element._stretching(a)
    }
    /// How many directions don't get lost.
    public var rank: Int { values.count { $0 > (values.first ?? 0) * .ulpOfOne * Element(max(to.count, from.count) / max(values.count, 1)) } }
    /// The matrix that undoes as much as can be undone: one row after another, as many as the first had columns.
    public var inverse: [Element] {
        let n = values.count, rows = n == 0 ? 0 : to.count / n, columns = n == 0 ? 0 : from.count / n, known = rank
        let left = [Element](capacity: columns * known) { all in for c in 0..<columns { for k in 0..<known { all.append(from[k * columns + c] / values[k]) } } }
        var all = [Element](repeating: 0, count: rows * columns), out = all.mutableSpan
        if known > 0 { out.add(product: MatrixSpan(left.span, rows: columns, columns: known), MatrixSpan(to.span, rows: known, columns: rows)) }
        return all
    }
}

private var block: Int { 32 }

/// Turns of neighbours, from the row before `end` and the one at it on upwards.
private struct Round<Element> {
    let end: Int
    var turns: [(c: Element, s: Element)]
    /// So many rounds are done at once.
    static var together: Int { 48 }
}

extension TiledElement {
    /// Makes the largest number about 1, so that squares are neither too large nor too small. Gives what everything has to be multiplied by afterwards, which is a power of two and so rounds nothing.
    private static func normalize(_ a: inout [Self]) -> Self {
        let most = a.reduce(0) { max($0, abs($1)) }
        if most == 0 || !most.isFinite { return 1 }
        let scale = Self(sign: .plus, exponent: most.exponent, significand: 1)
        for i in a.indices { a[i] /= scale }
        return scale
    }
    /// A mirror that lays a row along its first direction: 1 − share · v · v, where v takes the place of the row and begins with 1. `length` is what the first number becomes.
    @inline(__always) private static func mirror(_ a: inout MutableSpan<Self>, _ at: Int, _ count: Int) -> (share: Self, length: Self) {
        let first = a[at], rest = count > 1 ? a.span.product(at + 1, at + 1, count - 1) : 0
        a[at] = 1
        if rest == 0 { return (0, first) }
        let length = (first * first + rest).squareRoot(), end = first > 0 ? -length : length
        a.scale(at + 1..<at + count, by: 1 / (first - end))
        return ((end - first) / end, end)
    }
    /// Mirrors rows at several mirrors, one after the other. Together they are 1 − vᵀ · t · v, so it takes three products and no loop.
    /// - Parameters:
    ///   - x: Rows of `m` numbers.
    ///   - v: The mirrors, as rows of `m` numbers as well. Those before `numbers.lowerBound` are zeros.
    private static func reflect(_ x: inout MutableSpan<Self>, _ rows: Range<Int>, at v: Span<Self>, _ shares: [Self], _ numbers: Range<Int>, _ m: Int, backward: Bool) {
        let from = numbers.lowerBound, wide = m - from, b = numbers.count
        if rows.isEmpty || wide == 0 { return }
        var t = [Self](repeating: 0, count: b * b)
        for i in 0..<b {
            let s = shares[from + i], both = (0..<i).map { v.product((from + $0) * m + from, (from + i) * m + from, wide) }
            t[i * b + i] = s
            for j in 0..<i { var sum: Self = 0; for l in j..<i { sum += t[j * b + l] * both[l] }; t[j * b + i] = -s * sum }
        }
        let mirrors = MatrixSpan(v.extracting(droppingFirst: from * m + from), rows: b, columns: wide, stride: m), turned = mirrors.numbers(turned: true)
        let here = x.span.copied(at: rows.lowerBound * m + from, rows: rows.count, columns: wide, stride: m)
        let shape = t.span.copied(rows: b, columns: b, stride: b, turned: backward, times: -1)
        var has = [Self](repeating: 0, count: rows.count * b), loses = has
        do { var all = has.mutableSpan; all.add(product: MatrixSpan(here.span, rows: rows.count, columns: wide), MatrixSpan(turned.span, rows: wide, columns: b)) }
        do { var all = loses.mutableSpan; all.add(product: MatrixSpan(has.span, rows: rows.count, columns: b), MatrixSpan(shape.span, rows: b, columns: b)) }
        var part = x._mutatingExtracting(droppingFirst: rows.lowerBound * m + from)
        part.add(product: MatrixSpan(loses.span, rows: rows.count, columns: b), mirrors, stride: m)
    }
    /// - Parameter a: The columns of the matrix, one after the other.
    static func qr(_ a: MatrixSpan<Self>) -> (directions: [Self], upper: [Self]) { qr(a.numbers(turned: true), rows: a.rows, columns: a.columns) }
    private static func qr(_ a: [Self], rows m: Int, columns n: Int) -> (directions: [Self], upper: [Self]) {
        let k = min(m, n)
        var a = a, upper = [Self](repeating: 0, count: k * n), shares = [Self](repeating: 0, count: k), mirrors = [Self](repeating: 0, count: k * m), q = mirrors
        let scale = normalize(&a)
        var all = a.mutableSpan
        for start in stride(from: 0, to: k, by: block) {
            let end = min(start + block, k)
            for i in start..<end {
                for r in 0..<i { upper[r * n + i] = all[i * m + r] * scale }
                let (share, length) = mirror(&all, i * m + i, m - i)
                shares[i] = share; upper[i * n + i] = length * scale
                for c in i + 1..<max(end, i + 1) where share != 0 { all.add(-share * all.span.product(c * m + i, i * m + i, m - i), times: i * m + i, to: c * m + i, m - i) }
                for r in i..<m { mirrors[i * m + r] = all[i * m + r] }
            }
            reflect(&all, end..<n, at: mirrors.span, shares, start..<end, m, backward: false)
        }
        for c in k..<max(n, k) { for r in 0..<k { upper[r * n + c] = all[c * m + r] * scale } }
        var out = q.mutableSpan
        for i in 0..<k { out[i * m + i] = 1 }
        for start in stride(from: 0, to: k, by: block).reversed() { reflect(&out, start..<k, at: mirrors.span, shares, start..<min(start + block, k), m, backward: true) }
        return (q, upper)
    }

    /// Turns rows of `n` numbers as several rounds say.
    ///
    /// A turn needs what the round before has done to its two rows, and that is not more than one row further on. So some turns of all rounds can be done before all others, if each round begins one row higher than the
    /// one before. What they do together is a small matrix, and multiplying by that is many times as fast as turning row by row.
    private static func turn(_ x: inout MutableSpan<Self>, _ n: Int, _ rounds: [Round<Self>]) {
        guard let top = rounds.map({ $0.end }).max(), let bottom = rounds.map({ $0.end - $0.turns.count }).min() else { return }
        let wide = Round<Self>.together
        var low = top
        repeat {
            low -= wide
            let first = max(low, 0), last = min(low + wide + rounds.count, n), count = last - first
            var all = [Self](repeating: 0, count: count * count), isUsed = false
            for i in 0..<count { all[i * count + i] = 1 }
            do {
                var matrix = all.mutableSpan
                for (k, round) in rounds.enumerated() {
                    for i in stride(from: min(low + k + wide, round.end) - 1, through: max(low + k, round.end - round.turns.count), by: -1) {
                        let t = round.turns[round.end - 1 - i]
                        matrix.turn((i - first) * count, (i + 1 - first) * count, count, t.c, t.s)
                        isUsed = true
                    }
                }
            }
            if !isUsed { continue }
            let old = x.span.copied(at: first * n, rows: count, columns: n, stride: n)
            for i in first * n..<last * n { x[i] = 0 }
            x.add(product: all, old, rows: count, inner: count, columns: n, at: first * n, stride: n)
            // The last round is so many rows behind the first.
        } while low + rounds.count - 1 > bottom
    }
    static func axes(_ a: MatrixSpan<Self>) -> (values: [Self], directions: [Self]) { axes(a.numbers(), a.rows) }
    private static func axes(_ a: [Self], _ n: Int) -> (values: [Self], directions: [Self]) {
        var a = a, d = [Self](repeating: 0, count: n), e = d, shares = d, z = [Self](repeating: 0, count: n * n), mirrors = z, w = d
        for r in 0..<n { for c in 0..<r { a[c * n + r] = a[r * n + c] } }
        let scale = normalize(&a)
        var all = a.mutableSpan, turned = z.mutableSpan
        // First everything but the diagonal and its neighbours becomes zero. Mirrors from both sides do that, one for each row.
        for k in 0..<n {
            d[k] = all[k * n + k]
            let from = k + 1, count = n - from
            if count == 0 { break }
            (shares[k], e[k]) = mirror(&all, k * n + from, count)
            let share = shares[k]
            if share == 0 { continue }
            var both: Self = 0
            for r in from..<n { w[r] = share * all.span.product(r * n + from, k * n + from, count); both += w[r] * all[k * n + r] }
            for r in from..<n { w[r] -= share / 2 * both * all[k * n + r] }
            for r in from..<n { mirrors[k * n + r] = all[k * n + r] }
            let v = mirrors.span.extracting(k * n + from..<(k + 1) * n)
            for r in from..<n { all.add(-v[r - from], times: w.span.extracting(from..<n), -w[r], times: v, to: r * n + from) }
        }
        for i in 0..<n { turned[i * n + i] = 1 }
        for start in stride(from: 0, to: n, by: block).reversed() { reflect(&turned, start..<n, at: mirrors.span, shares, start..<min(start + block, n), n, backward: true) }
        // Then the neighbours go as well, in rounds of small turns. With a good guess of a value in each round it takes two of them for each.
        var rounds: [Round<Self>] = []
        for l in 0..<n {
            for _ in 0..<60 {
                var m = l
                while m < n - 1, abs(e[m]) > .ulpOfOne * (abs(d[m]) + abs(d[m + 1])) { m += 1 }
                if m == l { break }
                let half = (d[l + 1] - d[l]) / (2 * e[l]), root = (half * half + 1).squareRoot()
                var g = d[m] - d[l] + e[l] / (half + (half < 0 ? -root : root)), s: Self = 1, c: Self = 1, p: Self = 0, isWhole = true, round = Round<Self>(end: m, turns: [])
                for i in (l..<m).reversed() {
                    let f = s * e[i], b = c * e[i], r = (f * f + g * g).squareRoot()
                    e[i + 1] = r
                    if r == 0 { d[i + 1] -= p; e[m] = 0; isWhole = false; break }
                    s = f / r; c = g / r
                    let next = d[i + 1] - p, t = (d[i] - next) * s + 2 * c * b
                    p = s * t; d[i + 1] = next + p; g = c * t - b
                    round.turns.append((c, s))
                }
                if isWhole { d[l] -= p; e[l] = g; e[m] = 0 }
                rounds.append(round)
                if rounds.count == Round<Self>.together { turn(&turned, n, rounds); rounds.removeAll(keepingCapacity: true) }
            }
        }
        turn(&turned, n, rounds)
        let order = (0..<n).sorted { d[$0] < d[$1] }
        return (order.map { d[$0] * scale }, rows(turned.span, order, n))
    }

    private static func product(_ a: [Self], _ b: [Self], _ rows: Int, _ inner: Int, _ columns: Int) -> [Self] {
        var c = [Self](repeating: 0, count: rows * columns), all = c.mutableSpan
        all.add(product: a, b, rows: rows, inner: inner, columns: columns, at: 0, stride: columns)
        return c
    }
    /// Some rows in another order.
    private static func rows(_ a: Span<Self>, _ order: [Int], _ n: Int) -> [Self] {
        var all = [Self](repeating: 0, count: order.count * n), out = all.mutableSpan
        for (to, from) in order.enumerated() { out.put(a.extracting(from * n..<(from + 1) * n), at: to * n, rows: 1, columns: n, stride: n) }
        return all
    }

    static func stretching(_ a: MatrixSpan<Self>) -> (values: [Self], to: [Self], from: [Self]) {
        if a.rows >= a.columns { return stretching(a.numbers(turned: true), rows: a.rows, columns: a.columns) }
        let (values, from, to) = stretching(a.numbers(), rows: a.columns, columns: a.rows)
        return (values, to, from)
    }
    /// For a matrix that has at least as many rows as columns.
    /// - Parameter a: Its columns, one after the other.
    private static func stretching(_ a: [Self], rows m: Int, columns n: Int) -> (values: [Self], to: [Self], from: [Self]) {
        // The triangle stretches as the matrix does. Each two of its rows are turned until they are at right angles, again and again until all are.
        var (q, w) = qr(a, rows: m, columns: n)
        let scale = normalize(&w)
        // The axes of the triangle times itself are almost there already. They aren't exact where something is small, as squares are smaller still: that is what is left to do.
        var turns = axes(product(w, w.span.copied(rows: n, columns: n, stride: n, turned: true), n, n, n), n).directions
        w = product(turns, w, n, n, n)
        var long = w.mutableSpan, all = turns.mutableSpan
        for _ in 0..<40 {
            var squares = (0..<n).map { long.span.product($0 * n, $0 * n, n) }, isDone = true
            for p in 0..<n { for r in p + 1..<max(n, p + 1) {
                let both = long.span.product(p * n, r * n, n)
                if !(abs(both) > .ulpOfOne * 4 * (squares[p] * squares[r]).squareRoot()) { continue }
                isDone = false
                let half = (squares[r] - squares[p]) / (2 * both), t = (half < 0 ? -1 : 1) / (abs(half) + (1 + half * half).squareRoot()), c = 1 / (1 + t * t).squareRoot()
                long.turn(p * n, r * n, n, c, c * t); all.turn(p * n, r * n, n, c, c * t)
                squares[p] -= t * both; squares[r] += t * both
            } }
            if isDone { break }
        }
        let lengths = (0..<n).map { long.span.product($0 * n, $0 * n, n).squareRoot() }, order = (0..<n).sorted { lengths[$0] > lengths[$1] }
        var from: [Self] = []
        for k in order {
            if lengths[k] > .leastNormalMagnitude { for c in 0..<n { from.append(long[k * n + c] / lengths[k]) }; continue }
            // What gets lost has no direction. Any will do that is at right angles to all others.
            var best: [Self] = [], most: Self = 0
            for c in 0..<n where most < 0.5 {
                var v = [Self](repeating: 0, count: n)
                v[c] = 1
                for _ in 0..<2 { for o in 0..<from.count / max(n, 1) { var sum: Self = 0; for i in 0..<n { sum += v[i] * from[o * n + i] }; for i in 0..<n { v[i] -= sum * from[o * n + i] } } }
                let length = v.reduce(0) { $0 + $1 * $1 }.squareRoot()
                if length > most { most = length; best = v.map { $0 / length } }
            }
            from += best
        }
        return (order.map { lengths[$0] * scale }, product(rows(all.span, order, n), q, n, n, m), from)
    }
}

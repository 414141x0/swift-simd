// MatrixKit/Halves.swift
// Two kinds of matrices that have next to no numbers are solved half by half: of one half, of the other half, and then of both together.

/// Finds the values and the axes of a symmetric matrix that has numbers only on its diagonal and next to it.
///
/// Without the one number in the middle, both halves would have nothing to do with each other. So each is solved by itself, and ``Secular`` tells what that number changes. Each new axis is a sum of the old ones. That is a
/// product of matrices, and it is where the time goes: what is left takes only as many steps as there are numbers in a few rows.
struct BandHalves<Element: MatrixElement>: Sendable {
    /// In the beginning the diagonal, and in the end the values. What is next to it: each number couples a row and the next one.
    var values: [Double], beside: [Double]
    /// Which row has the least value, and so on.
    private(set) var order: [Int]
    var axes: Directions<Element>
    private var weights: [Double]

    init(size: Int, hasAxes: Bool) {
        values = [Double](repeating: 0, count: size); beside = values; weights = values
        order = [Int](repeating: 0, count: size)
        axes = Directions(size: size, isWhole: hasAxes)
    }
}

extension BandHalves where Element: TiledElement {
    mutating func solve() { if !values.isEmpty { solve(values.indices) } }

    private mutating func solve(_ range: Range<Int>) {
        if range.count <= 32 { return solveSmall(range) }
        let middle = range.lowerBound + range.count / 2, coupling = beside[middle - 1]
        // What is taken away here comes back with the coupling, which is then one direction times itself.
        values[middle - 1] -= abs(coupling); values[middle] -= abs(coupling)
        solve(range.lowerBound..<middle); solve(middle..<range.upperBound)
        join(range, middle, coupling)
    }
    /// Turns neighbours until nothing is left next to the diagonal. With a good guess of a value in each round it takes less than two rounds for each.
    private mutating func solveSmall(_ range: Range<Int>) {
        let n = range.count, start = range.lowerBound, least = Double(Element.ulpOfOne) / 8
        var d = InlineArray<32, Double> { $0 < n ? values[start + $0] : 0 }, e = InlineArray<32, Double> { $0 < n - 1 ? beside[start + $0] : 0 }
        var all = InlineArray<1024, Double>(repeating: 0), rows = all.mutableSpan
        for i in 0..<n { rows[i * 33] = 1 }
        for l in 0..<n {
            for _ in 0..<60 {
                var m = l
                while m < n - 1, abs(e[m]) > least * (abs(d[m]) + abs(d[m + 1])) { m += 1 }
                if m == l { break }
                let half = (d[l + 1] - d[l]) / (2 * e[l]), root = (half * half + 1).squareRoot()
                var g = d[m] - d[l] + e[l] / (half + (half < 0 ? -root : root)), s = 1.0, c = 1.0, p = 0.0, isWhole = true
                for i in (l..<m).reversed() {
                    let f = s * e[i], b = c * e[i], r: Double
                    (c, s, r) = angle(g, f)
                    e[i + 1] = r
                    if r == 0 { d[i + 1] -= p; e[m] = 0; isWhole = false; break }
                    let next = d[i + 1] - p, t = (d[i] - next) * s + 2 * c * b
                    p = s * t; d[i + 1] = next + p; g = c * t - b
                    rows.turn(i * 32, (i + 1) * 32, 32, c, s)
                }
                if isWhole { d[l] -= p; e[l] = g; e[m] = 0 }
            }
        }
        let list = d.span.smallestFirst(n)
        axes.begin(range, range, with: rows.span, list.span)
        for i in 0..<n { values[start + i] = d[list[i]]; order[start + i] = start + i }
    }
    private mutating func join(_ range: Range<Int>, _ middle: Int, _ coupling: Double) {
        // What the coupling is made of: the numbers of all axes in the two rows that it couples.
        let root = 0.5.squareRoot(), other = coupling < 0 ? -root : root
        for r in range { weights[r] = r < middle ? root * axes.number(r, middle - 1, isLast: true) : other * axes.number(r, middle, isLast: false) }
        axes.widen(range.lowerBound..<middle, middle..<range.upperBound)
        let most = range.reduce(2 * abs(coupling)) { max($0, abs(values[$1])) }, unit = most.powerOfTwo, factor = 2 * abs(coupling) / unit, precision = Double(Element.ulpOfOne)
        for r in range { values[r] /= unit }
        let seam = Seam(range.lowerBound..<middle, middle..<range.upperBound, order, &values, &weights, factor: factor, least: 4 * precision)
        for turn in seam.turns { axes.turn(turn, range) }
        if seam.kept.isEmpty { for (i, r) in seam.gone.enumerated() { order[range.lowerBound + i] = r; values[r] *= unit }; return }
        var places = Secular(poles: seam.kept.map { values[$0] }, weights: seam.kept.map { weights[$0] }, factor: factor, isSquared: false, precision: precision.squareRoot() / 64)
        places.makeExact()
        axes.join(seam, range, range, at: middle, isLast: range.count == values.count) { places.parts(of: $0, &$1) }
        let found = seam.kept.indices.map { places.value($0) } + seam.gone.map { values[$0] }, sorted = found.indices.sorted { found[$0] < found[$1] }
        for (i, r) in range.enumerated() { values[r] = found[i] * unit; order[r] = range.lowerBound + sorted[i] }
    }
}

/// Finds how much a matrix stretches that has numbers only on its diagonal and right of it, and which directions.
///
/// The row in the middle couples both halves. Without it, the first half has one column more than it has rows, so there is a direction that gets lost in it. The second one may have that too. The new directions are made of the old
/// ones, of the one that gets lost, and of the row itself: that is the same equation again, for the squares of all values.
struct StairHalves<Element: MatrixElement>: Sendable {
    /// In the beginning the diagonal, and in the end the values. What is right of it in each row.
    var values: [Double], beside: [Double]
    /// Which row has the least value, and so on.
    private(set) var order: [Int]
    /// Where each direction is laid, and which one it is.
    var to: Directions<Element>, from: Directions<Element>
    private var weights: [Double]

    init(size: Int, hasDirections: Bool) {
        values = [Double](repeating: 0, count: size); beside = values; weights = values
        order = [Int](repeating: 0, count: size)
        to = Directions(size: size, isWhole: hasDirections); from = to
    }
}

extension StairHalves where Element: TiledElement {
    mutating func solve() { if !values.isEmpty { solve(values.indices) } }

    /// The columns that some rows have numbers in. There is one more than there are rows, if there are rows after them. The direction that gets lost is then in the row after them.
    private func columns(_ rows: Range<Int>) -> Range<Int> { rows.lowerBound..<min(rows.upperBound + 1, values.count) }

    private mutating func solve(_ range: Range<Int>) {
        if range.count < 32 { return solveSmall(range) }
        let middle = range.lowerBound + range.count / 2
        solve(range.lowerBound..<middle); solve(middle + 1..<range.upperBound)
        join(range, middle)
    }
    /// Turns neighbours on both sides until nothing is left right of the diagonal.
    private mutating func solveSmall(_ range: Range<Int>) {
        let n = range.count, start = range.lowerBound, columns = columns(range), isWide = columns.count > n
        var d = InlineArray<32, Double> { $0 < n ? values[start + $0] : 0 }, e = InlineArray<32, Double> { $0 + 1 < columns.count ? beside[start + $0] : 0 }
        var left = InlineArray<1024, Double>(repeating: 0), right = left, to = left.mutableSpan, from = right.mutableSpan
        for i in 0..<32 { to[i * 33] = 1; from[i * 33] = 1 }
        if isWide {
            // The last column is turned away. That puts numbers below the diagonal, which go back to where they were.
            for i in 0..<n {
                let (c, s, r) = angle(d[i], e[i])
                d[i] = r; e[i] = 0
                if i + 1 < n { e[i] = s * d[i + 1]; d[i + 1] *= c }
                from.turn(i * 32, (i + 1) * 32, 32, c, -s)
            }
            for i in 0..<n - 1 {
                let (c, s, r) = angle(d[i], e[i])
                d[i] = r; e[i] = s * d[i + 1]; d[i + 1] *= c
                to.turn(i * 32, (i + 1) * 32, 32, c, -s)
            }
        }
        let most = (0..<n).reduce(0) { max($0, abs(d[$1]), $1 + 1 < n ? abs(e[$1]) : 0) }, least = Double(Element.ulpOfOne) / 8 * most
        for k in (0..<n).reversed() {
            for _ in 0..<60 {
                // From `l` to `k` all numbers right of the diagonal matter.
                var l = k
                while l > 0, abs(e[l - 1]) > least {
                    if abs(d[l - 1]) <= least {
                        // Nothing is on the diagonal there. So what is right of it can be turned away, row by row.
                        var f = e[l - 1]
                        e[l - 1] = 0
                        for i in l...k {
                            let (c, s, r) = angle(d[i], f)
                            d[i] = r; f = 0
                            if i < k { f = -s * e[i]; e[i] *= c }
                            to.turn((l - 1) * 32, i * 32, 32, c, s)
                            if abs(f) <= least { break }
                        }
                        break
                    }
                    l -= 1
                }
                if l == k { break }
                // A guess from the last two rows, and then one round of turns from the right and from the left.
                let z = d[k], y = d[k - 1], h = e[k - 1], g = k - 1 > l ? e[k - 2] : 0
                var x = d[l], f = ((y - z) * (y + z) + (g - h) * (g + h)) / (2 * h * y)
                f = ((x - z) * (x + z) + h * (y / (f + (f < 0 ? -1 : 1) * (f * f + 1).squareRoot()) - h)) / x
                var c = 1.0, s = 1.0
                for j in l..<k {
                    var g = e[j], y = d[j + 1], h = s * g
                    g *= c
                    var r: Double
                    (c, s, r) = angle(f, h)
                    if j > l { e[j - 1] = r }
                    f = x * c + g * s; g = g * c - x * s; h = y * s; y *= c
                    from.turn(j * 32, (j + 1) * 32, 32, c, -s)
                    (c, s, r) = angle(f, h)
                    d[j] = r
                    f = c * g + s * y; x = c * y - s * g
                    to.turn(j * 32, (j + 1) * 32, 32, c, -s)
                }
                e[k - 1] = f; d[k] = x
            }
            if d[k] < 0 { d[k] = -d[k]; for i in 0..<32 { from[k * 32 + i] = -from[k * 32 + i] } }
        }
        var list = d.span.smallestFirst(n)
        self.to.begin(range, range, with: to.span, list.span)
        if isWide { list[n] = n }
        self.from.begin(start..<start + columns.count, columns, with: from.span, list.span)
        for i in 0..<n { values[start + i] = d[list[i]]; order[start + i] = start + i }
    }
    private mutating func join(_ range: Range<Int>, _ middle: Int) {
        let most = range.reduce(abs(beside[middle])) { max($0, abs(values[$1])) }, unit = most.powerOfTwo
        to.begin(middle)
        // Nothing but zeros. Then any directions will do, and there are some already.
        if !most.isNormal { for r in range { values[r] = 0; order[r] = r }; return }
        for r in range { values[r] /= unit }
        let columns = columns(range), first = values[middle], second = beside[middle] / unit, least = 4 * Double(Element.ulpOfOne)
        for r in range { weights[r] = r <= middle ? first * from.number(r, middle, isLast: true) : second * from.number(r, middle + 1, isLast: false) }
        let isWide = columns.count > range.count, lost = isWide ? second * from.number(range.upperBound, middle + 1, isLast: false) : 0
        from.widen(range.lowerBound..<middle + 1, middle + 1..<columns.upperBound)
        if isWide {
            // Two directions get lost. They are turned until only one of them feels the coupling, and the other one still gets lost.
            let x = weights[middle], y = lost, both = (x * x + y * y).squareRoot()
            if both > 0 { from.turn(Seam.Turn(first: middle, second: range.upperBound, c: x / both, s: -y / both), columns); weights[middle] = both }
        }
        values[middle] = 0
        var seam = Seam(range.lowerBound..<middle, middle + 1..<range.upperBound, order, &values, &weights, factor: 1, least: least)
        for turn in seam.turns { from.turn(turn, columns); to.turn(turn, range) }
        seam.keep(middle)
        // The first value is zero, and so no other one may be.
        if seam.kept.count > 1 { values[seam.kept[1]] = max(values[seam.kept[1]], least / 2) }
        if abs(weights[middle]) <= least { weights[middle] = least }
        let poles = seam.kept.map { values[$0] }
        var places = Secular(poles: poles, weights: seam.kept.map { weights[$0] }, factor: 1, isSquared: true, precision: least.squareRoot() / 128)
        places.makeExact()
        let isLast = range.count == values.count
        to.join(seam, range, range, at: middle + 1, isLast: true) { j, line in
            if j > 0 { places.parts(of: j, times: poles[j], &line) } else { for i in line.indices { line[i] = -1 } }
        }
        if isWide { seam[middle] = .both }
        from.join(seam, range, columns, at: middle + 1, isLast: isLast) { places.parts(of: $0, &$1) }
        let found = seam.kept.indices.map { places.value($0) } + seam.gone.map { values[$0] }, sorted = found.indices.sorted { found[$0] < found[$1] }
        for (i, r) in range.enumerated() { values[r] = found[i] * unit; order[r] = range.lowerBound + sorted[i] }
    }
}

/// The angle by which two rows are turned, so that the second of these two numbers becomes zero. Gives what the first one becomes too.
@inline(__always) private func angle(_ a: Double, _ b: Double) -> (c: Double, s: Double, length: Double) {
    let squares = a * a + b * b
    if squares > 1e-280 { let r = squares.squareRoot(); return (a / r, b / r, r) }
    // Squares of such small numbers aren't exact, and then the turn would change lengths.
    let most = max(abs(a), abs(b))
    if most < .leastNormalMagnitude { return (1, 0, 0) }
    let (x, y) = (a / most, b / most), r = (x * x + y * y).squareRoot()
    return (x / r, y / r, r * most)
}

extension Double {
    /// Divided by this, a number that isn't zero is between 1 and 2, and nothing is rounded. What is made of the halves would be too large or too small otherwise, if their numbers are.
    fileprivate var powerOfTwo: Double { isNormal ? Double(sign: .plus, exponent: exponent, significand: 1) : 1 }
}

extension Span<Double> {
    /// Where the least of the first numbers is, and then the next one.
    fileprivate func smallestFirst(_ n: Int) -> InlineArray<32, Int> {
        var list = InlineArray<32, Int> { $0 }
        for i in 1..<max(n, 1) { var j = i; while j > 0, self[list[j]] < self[list[j - 1]] { list.swapAt(j, j - 1); j -= 1 } }
        return list
    }
}

// MatrixKit/Directions.swift
// Directions that are found half by half, and what happens where two halves meet.

/// Directions at right angles to each other, one in each row. First those of a few rows of a matrix are known, and then those of two halves become those of both.
///
/// If nobody wants them, only the first and the last number of each are kept. That is all one has to know to put two halves together.
struct Directions<Element: MatrixElement>: Sendable {
    let size: Int
    private let isWhole: Bool
    private var all: Room<Element>, ends: [Double]
    /// To work in: the directions as they were, and what the new ones are made of.
    private var old: Room<Element>, between: Room<Element>

    init(size: Int, isWhole: Bool) {
        self.size = size; self.isWhole = isWhole
        all = Room(isWhole ? size * Room<Element>.stride(size) : 0)
        old = all; between = all
        ends = [Double](repeating: 0, count: isWhole ? 0 : 2 * size)
    }
    var whole: Part { Part(rows: size, columns: size, stride: Room<Element>.stride(size)) }
}

extension Directions where Element: TiledElement {
    /// One number of a direction, in the first or in the last column that it has numbers in.
    func number(_ row: Int, _ column: Int, isLast: Bool) -> Double { isWhole ? Double(all.span[whole[row, column]]) : ends[2 * row + (isLast ? 1 : 0)] }

    /// Puts some directions here. All other numbers in their rows become zero.
    /// - Parameters:
    ///   - numbers: Thirty-two for each direction.
    ///   - order: Which one comes first, and so on.
    mutating func begin(_ rows: Range<Int>, _ columns: Range<Int>, with numbers: Span<Double>, _ order: Span<Int>) {
        if !isWhole {
            for i in 0..<rows.count { ends[2 * (rows.lowerBound + i)] = numbers[order[i] * 32]; ends[2 * (rows.lowerBound + i) + 1] = numbers[order[i] * 32 + columns.count - 1] }
            return
        }
        let whole = whole
        var out = all.mutableSpan
        for i in 0..<rows.count {
            for c in 0..<whole.columns { out[whole[rows.lowerBound + i, c]] = 0 }
            for c in 0..<columns.count { out[whole[rows.lowerBound + i, columns.lowerBound + c]] = Element(numbers[order[i] * 32 + c]) }
        }
    }
    /// Puts the direction here that has only one number.
    mutating func begin(_ row: Int) {
        if !isWhole { return }
        let whole = whole
        var out = all.mutableSpan
        for c in 0..<whole.columns { out[whole[row, c]] = c == row ? 1 : 0 }
    }
    /// Says that two halves become one. A direction of the first has nothing in the last column of both, and one of the second has nothing in the first column.
    mutating func widen(_ first: Range<Int>, _ second: Range<Int>) {
        if isWhole { return }
        for r in first { ends[2 * r + 1] = 0 }
        for r in second { ends[2 * r] = 0 }
    }
    mutating func turn(_ turn: Seam.Turn, _ columns: Range<Int>) {
        if isWhole {
            let whole = whole
            var out = all.mutableSpan
            return out.turn(whole[turn.first, columns.lowerBound], whole[turn.second, columns.lowerBound], columns.count, Element(turn.c), Element(turn.s))
        }
        for i in 0..<2 {
            let p = ends[2 * turn.first + i], q = ends[2 * turn.second + i]
            ends[2 * turn.first + i] = turn.c * p - turn.s * q; ends[2 * turn.second + i] = turn.c * q + turn.s * p
        }
    }
    /// Makes the directions of both halves. Each new one is a sum of the old ones that are kept, and those that are gone follow as they are.
    /// - Parameters:
    ///   - middle: The first column of the second half.
    ///   - isLast: Whether nothing comes afterwards, so that nobody asks for the ends.
    ///   - parts: Writes how much of one that is kept is in each of the new ones. They needn't have the length 1.
    mutating func join(_ seam: Seam, _ rows: Range<Int>, _ columns: Range<Int>, at middle: Int, isLast: Bool, parts: (Int, inout MutableSpan<Double>) -> Void) {
        if !isWhole && isLast { return }
        let k = seam.kept.count, n = columns.count, start = rows.lowerBound, half = middle - columns.lowerBound
        var line = [Double](repeating: 0, count: k), squares = line
        if !isWhole {
            var new = [Double](repeating: 0, count: 2 * rows.count)
            for (j, r) in seam.kept.enumerated() {
                do { var span = line.mutableSpan; parts(j, &span) }
                let first = ends[2 * r], last = ends[2 * r + 1]
                for i in 0..<k { let x = line[i]; squares[i] += x * x; new[2 * i] += x * first; new[2 * i + 1] += x * last }
            }
            for i in 0..<k { let scale = 1 / squares[i].squareRoot(); new[2 * i] *= scale; new[2 * i + 1] *= scale }
            for (i, r) in seam.gone.enumerated() { new[2 * (k + i)] = ends[2 * r]; new[2 * (k + i) + 1] = ends[2 * r + 1] }
            for i in new.indices { ends[2 * start + i] = new[i] }
            return
        }
        // Directions that are zero in one half come first and last, so that zeros needn't be multiplied.
        let space = whole[0..<rows.count, 0..<n], here = whole[rows, columns]
        let counts = (seam.kept.count { seam[$0] == .first }, seam.kept.count { seam[$0] == .both })
        var next = (0, counts.0, counts.0 + counts.1)
        var all = all.taken(), old = old.taken(), between = between.taken()
        defer { (self.all, self.old, self.between) = (all, old, between) }
        var out = all.mutableSpan, copies = old.mutableSpan, numbers = between.mutableSpan
        for (j, r) in seam.kept.enumerated() {
            let place: Int
            switch seam[r] { case .first: place = next.0; next.0 += 1; case .both: place = next.1; next.1 += 1; case .second: place = next.2; next.2 += 1 }
            copies.put(MatrixSpan(out.span, whole[r..<r + 1, columns]), to: space[place..<place + 1, 0..<n])
            var span = line.mutableSpan
            parts(j, &span)
            numbers.take(line.span, at: space[place, 0], &squares)
        }
        for (i, r) in seam.gone.enumerated() { copies.put(MatrixSpan(out.span, whole[r..<r + 1, columns]), to: space[k + i..<k + i + 1, 0..<n]) }
        let scales = squares.map { Element(1 / $0.squareRoot()) }
        for j in 0..<k { numbers.multiply(space[j, 0], by: scales.span) }
        for (some, columns) in [(0..<counts.0 + counts.1, 0..<half), (counts.0..<k, half..<n)] {
            let to = here[0..<k, columns]
            if some.isEmpty { for r in 0..<k { for i in to.row(r) { out[i] = 0 } }; continue }
            out.add(turned: MatrixSpan(numbers.span, space[some, 0..<k]), MatrixSpan(copies.span, space[some, columns]), to: to, .fresh)
        }
        if k < rows.count { out.put(MatrixSpan(copies.span, space[k..<rows.count, 0..<n]), to: here[k..<rows.count, 0..<n]) }
    }
    /// Gives the directions away, as columns and in another order. The memory has to be given back.
    mutating func taken(_ order: [Int]) -> Room<Element> {
        let whole = whole
        do {
            var copies = old.taken(), out = copies.mutableSpan
            for (i, r) in order.enumerated() { out.put(MatrixSpan(all.span, whole[r..<r + 1, 0..<size]), to: whole[i..<i + 1, 0..<size]) }
            old = copies
        }
        var room = all.taken(), out = room.mutableSpan
        out.turn(MatrixSpan(old.span, whole), to: whole)
        return room
    }
    mutating func giveBack(_ room: inout Room<Element>) { all = room.taken() }
}

/// Where two halves of a problem meet: which of their directions change, and which don't.
///
/// A direction that hardly feels the coupling stays what it is. And if two values are almost the same, their directions can be turned until only one of the two feels it. For most matrices that is so for many of them, and
/// what is never touched takes no time.
struct Seam {
    /// Where a direction has numbers.
    enum Half { case first, both, second }
    /// Turns two directions by an angle.
    struct Turn { var first: Int, second: Int, c: Double, s: Double }

    /// From the least value to the most.
    private(set) var kept: [Int] = [], gone: [Int] = []
    private(set) var turns: [Turn] = []
    private var halves: [Half]
    private let start: Int

    /// - Parameters:
    ///   - order: For each half, which of its values is the least, and so on.
    ///   - weights: How much each direction feels the coupling, which is `factor` times as large.
    ///   - least: Less than that doesn't matter.
    init(_ first: Range<Int>, _ second: Range<Int>, _ order: [Int], _ values: inout [Double], _ weights: inout [Double], factor: Double, least: Double) {
        start = first.lowerBound
        halves = [Half](repeating: .first, count: second.upperBound - start)
        for r in second { halves[r - start] = .second }
        kept.reserveCapacity(halves.count)
        var a = first.lowerBound, b = second.lowerBound, last: Int? = nil
        for _ in 0..<first.count + second.count {
            let isFirst = b == second.upperBound || (a < first.upperBound && values[order[a]] <= values[order[b]]), r = isFirst ? order[a] : order[b]
            if isFirst { a += 1 } else { b += 1 }
            if factor * abs(weights[r]) <= least { gone.append(r); continue }
            if let other = last {
                let x = weights[other], y = weights[r], both = (x * x + y * y).squareRoot(), c = y / both, s = x / both, p = values[other], q = values[r]
                if abs((q - p) * c * s) <= least {
                    weights[r] = both; values[other] = p * c * c + q * s * s; values[r] = p * s * s + q * c * c
                    if self[r] != self[other] { self[r] = .both }
                    turns.append(Turn(first: other, second: r, c: c, s: s))
                    gone.append(other)
                } else { kept.append(other) }
            }
            last = r
        }
        if let last { kept.append(last) }
    }
    subscript(row: Int) -> Half { get { halves[row - start] } set { halves[row - start] = newValue } }
    /// Keeps one more, which comes before all others.
    mutating func keep(_ row: Int) { kept.insert(row, at: 0) }
}

extension MutableSpan where Element: TiledElement {
    /// Puts numbers of twice the precision here, and adds up their squares.
    fileprivate mutating func take(_ line: Span<Double>, at: Int, _ squares: inout [Double]) {
        var out = _mutatingExtracting(at..<at + line.count), sums = squares.mutableSpan, all = sums._mutatingExtracting(first: line.count)
        for i in line.indices { let x = line[i]; out[i] = Element(x); all[i] += x * x }
    }
    /// Multiplies each number of a row by another one.
    fileprivate mutating func multiply(_ at: Int, by numbers: Span<Element>) {
        var out = _mutatingExtracting(at..<at + numbers.count)
        for i in numbers.indices { out[i] *= numbers[i] }
    }
}

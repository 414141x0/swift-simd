// MatrixKit/Mirrors.swift
// Mirrors: what lays one direction along another, and changes no length. Everything that looks for directions is made of them, as they make no error larger.

/// Some mirrors, one after the other, as a whole.
///
/// A mirror is 1 − share · vᵀ · v, for a row v. Some of them together are 1 − vᵀ · m⁻¹ · v, where v has a row for each, and m is a triangle: what is above the diagonal of v · vᵀ, and on it one divided by each share. So what they
/// do to a matrix takes two products, and solving with a small triangle in between.
///
/// The products are quickest if v is there with its rows as rows, and with its columns as rows as well.
struct Mirrors<Element: MatrixElement>: Sendable {
    /// So many are used together. The more there are, the less often the matrix has to be read and written again.
    static var together: Int { 64 }
    /// And so many are made by looking at each of them.
    static var few: Int { 32 }

    private var between: Triangles<Element>
    private var columns: Room<Element>, work: Room<Element>, line: Room<Element>

    /// - Parameters:
    ///   - length: How long the longest mirrors are.
    ///   - width: How many columns they are used on at once.
    init(length: Int, width: Int) {
        between = Triangles(size: Self.together, hasOnes: false)
        columns = Room(length * Self.together)
        work = Room(Self.together * Room<Element>.stride(width))
        line = Room(length)
    }
}

extension Mirrors where Element: TiledElement {
    /// Gets ready to use some mirrors.
    /// - Parameter rows: A row for each. What is before the beginning of a mirror are zeros.
    mutating func take(_ rows: MatrixSpan<Element>, _ shares: Span<Element>) {
        do { var all = columns.mutableSpan; all.turn(rows, to: Part(rows: rows.columns, columns: rows.rows, stride: Self.together)) }
        between.takeMirrors(MatrixSpan(columns.span, rows: rows.columns, columns: rows.rows, stride: Self.together), shares)
    }
    /// Puts the columns of a part of a matrix on the other side of the mirrors that were taken last.
    /// - Parameters:
    ///   - rows: The same rows that were taken.
    ///   - isBackward: Whether the last mirror comes first.
    mutating func reflect(_ x: inout MutableSpan<Element>, _ part: Part, rows: MatrixSpan<Element>, isBackward: Bool) {
        if part.isEmpty { return }
        let here = Part(rows: rows.rows, columns: part.columns, stride: Room<Element>.stride(part.columns)), columns = MatrixSpan(columns.span, rows: rows.columns, columns: rows.rows, stride: Self.together)
        var room = work.taken()
        do { var lengths = room.mutableSpan; lengths.add(turned: columns, MatrixSpan(x.span, part), to: here, .fresh); between.solve(&lengths, here, goesDown: !isBackward) }
        x.add(turned: rows, MatrixSpan(room.span, here), to: part, .minus)
        work = room
    }
    /// Puts columns on the other side of all mirrors of a matrix.
    /// - Parameters:
    ///   - all: A row for each.
    ///   - first: Where the first one begins. Each of the others begins one place later.
    ///   - isGrowing: Whether the columns have nothing but ones on their diagonal yet. Then the last mirrors only matter for the last columns.
    mutating func reflect(_ x: inout MutableSpan<Element>, _ part: Part, all: MatrixSpan<Element>, _ shares: Span<Element>, from first: Int, isBackward: Bool, isGrowing: Bool = false) {
        let count = min(all.rows, all.columns - first), together = Self.together
        for i in 0..<max(0, (count + together - 1) / together) {
            let start = (isBackward ? (count + together - 1) / together - 1 - i : i) * together, end = min(start + together, count), rows = all[start..<end, start + first..<all.columns]
            take(rows, shares.extracting(start..<end))
            reflect(&x, part[start + first..<all.columns, (isGrowing ? start : 0)..<part.columns], rows: rows, isBackward: isBackward)
        }
    }
}

extension Mirrors where Element: TiledElement {
    /// Makes a triangle of some columns, which are rows here, and leaves the mirrors that do it in their place.
    ///
    /// Eight of them at a time. Each column gets what the ones before in its eight do to it, or all eight if it comes after them. It is made in a place of its own.
    /// - Parameters:
    ///   - here: The columns, from the first row on that isn't done.
    ///   - r: Gets the triangle, with its rows as rows, at `triangle`.
    ///   - shares: Gets the share of each mirror, `from` a place on.
    mutating func makeTriangle(_ v: inout MutableSpan<Element>, _ here: Part, _ r: inout MutableSpan<Element>, _ triangle: Part, shares: inout MutableSpan<Element>, from: Int) {
        let some = 8, high = here.columns
        var both = InlineArray<64, Element>(repeating: 0), numbers = InlineArray<8, Element>(repeating: 0), line = line.mutableSpan
        for top in stride(from: 0, to: here.rows, by: some) {
            let end = min(top + some, here.rows), wide = top..<high
            for c in top..<here.rows {
                let known = top..<min(c, end), before = known.count, old = here[c..<c + 1, wide]
                line.put(MatrixSpan(v.span, old), to: Part(rows: 1, columns: wide.count, stride: wide.count))
                if before > 0 {
                    // One after the other: what a mirror does needs what the ones before did. That is a small triangle.
                    let rows = MatrixSpan(v.span, here[known, wide])
                    do { var out = numbers.mutableSpan; out.putByCore(productsOf: rows, line.span.extracting(first: wide.count)) }
                    for i in 0..<before {
                        for j in 0..<i { numbers[i] -= both[j * some + i] * numbers[j] }
                        numbers[i] *= shares[from + top + i]
                    }
                    line.addByCore(numbers.span.extracting(first: before), times: rows, .minus)
                    for i in 0..<before { r[triangle[top + i, c]] = line[i]; line[i] = 0 }
                }
                if c < end {
                    let (share, length) = line.takeMirror(before..<wide.count)
                    r[triangle[c, c]] = length; shares[from + c] = share
                    if before > 0 {
                        do { var out = numbers.mutableSpan; out.putByCore(productsOf: MatrixSpan(v.span, here[known, wide]), line.span.extracting(first: wide.count)) }
                        for i in 0..<before { both[i * some + before] = numbers[i] }
                    }
                }
                v.put(MatrixSpan(line.span, rows: 1, columns: wide.count), to: old)
            }
        }
    }
}

extension Triangles where Element: TiledElement {
    /// The triangle between some mirrors, and what undoes its squares.
    /// - Parameter columns: The mirrors, as columns.
    fileprivate mutating func takeMirrors(_ columns: MatrixSpan<Element>, _ shares: Span<Element>) {
        size = columns.columns
        let whole = whole
        var room = all.taken(), undone = down.taken()
        do {
            var numbers = room.mutableSpan, squares = undone.mutableSpan
            numbers.add(turned: columns, columns, to: whole, [.fresh, .upper])
            for i in 0..<size { numbers[whole[i, i]] = 1 / shares[i] }
            numbers.mirror(whole)
            for i in stride(from: 0, to: size, by: Self.side) { let rows = i..<min(i + Self.side, size); squares.undo(MatrixSpan(numbers.span, whole[both: rows]), Self.square(rows), isUpper: true, hasOnes: false) }
        }
        turnSquares(undone.span)
        all = room; down = undone
    }
}

extension MutableSpan where Element: TiledElement {
    /// Finds the mirror that lays a row along its first direction, and puts it into the place of the row. It begins with 1.
    ///
    /// If the row lies there already, no mirror is needed. Then it is all zeros, so that it does nothing.
    /// - Returns: Its share, and what the first number of the row becomes.
    mutating func takeMirror(_ row: Range<Int>) -> (share: Element, length: Element) {
        let first = self[row.lowerBound], rest = row.lowerBound + 1..<row.upperBound
        var squares = rest.isEmpty ? 0 : span.product(rest.lowerBound, rest.lowerBound, rest.count), from = first, scales: (Element, Element) = (1, 1)
        if !(squares >= .leastNormalMagnitude / .ulpOfOne / .ulpOfOne) {
            // Such small squares aren't exact. The numbers themselves are, so they are made larger first. One factor can't always be as large as that, but two can.
            let most = rest.isEmpty ? 0 : span.farthest(rest.lowerBound, rest.count)
            if most <= abs(first) * .ulpOfOne * .ulpOfOne { for i in row { self[i] = 0 }; return (1, first) }
            let half = -most.exponent / 2
            scales = (Element(sign: .plus, exponent: half, significand: 1), Element(sign: .plus, exponent: -most.exponent - half, significand: 1))
            self.scale(rest, by: scales.0); self.scale(rest, by: scales.1)
            from = first * scales.0 * scales.1
            squares = span.product(rest.lowerBound, rest.lowerBound, rest.count)
        }
        let length = (from * from + squares).squareRoot(), end = from > 0 ? -length : length
        self.scale(rest, by: 1 / (from - end))
        self[row.lowerBound] = 1
        return ((end - from) / end, end / scales.0 / scales.1)
    }
}

extension MatrixSpan where Element: TiledElement {
    /// What all numbers have to be divided by, so that their squares are neither too large nor too small. It is a power of two, which rounds nothing, and most of the time 1.
    /// - Returns: NaN if there is a number that isn't finite.
    func scale() -> Element {
        var most: Element = 0
        for r in 0..<rows where columns > 0 { let x = numbers.farthest(r * stride, columns); if !x.isFinite { return .nan }; most = max(most, x) }
        let few = Element.Exponent(Element.exponentBitCount * 4)
        return most == 0 || (most.exponent < few && most.exponent > -few) ? 1 : Element(sign: .plus, exponent: most.exponent, significand: 1)
    }
}

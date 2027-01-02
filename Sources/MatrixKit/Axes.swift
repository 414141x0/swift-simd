// MatrixKit/Axes.swift
// The directions that a symmetric matrix doesn't turn: its eigenvalues and eigenvectors.

/// What a symmetric matrix does: it stretches some directions, which are at right angles, and turns nothing.
///
///     let axes = Axes(covariance.span)
///     axes.values.last                                   // how long the longest one is
///
/// If only the values matter, ``values(of:)`` is some times as fast.
public struct Axes<Element: MatrixElement>: Sendable {
    /// How much each direction is stretched, from the least to the most.
    public fileprivate(set) var values: [Element]
    /// The directions, one after the other.
    public fileprivate(set) var directions: [Element]
    private let hasDirections: Bool
    private var tools: Tools?

    /// - Parameter a: Only what is on the diagonal and below it is looked at.
    public init(_ a: MatrixSpan<Element>) { self.init(a, hasDirections: true) }
    private init(_ a: MatrixSpan<Element>, hasDirections: Bool) {
        let n = a.rows
        self.hasDirections = hasDirections
        values = [Element](repeating: 0, count: n)
        directions = [Element](repeating: 0, count: hasDirections ? n * n : 0)
        update(a)
        tools = nil
    }
    /// Looks for the axes of another matrix of the same size. From the second time on, that takes no new memory.
    public mutating func update(_ a: MatrixSpan<Element>) {
        precondition(a.rows == a.columns, "A symmetric matrix has as many rows as columns")
        precondition(a.rows == values.count, "The matrix has another size")
        if !values.isEmpty { Element._takeApart(a, into: &self) }
    }
    /// The directions that belong to `values[i]`.
    public subscript(i: Int) -> ArraySlice<Element> { directions[i * values.count..<(i + 1) * values.count] }

    /// Only how much each direction is stretched, from the least to the most.
    public static func values(of a: MatrixSpan<Element>) -> [Element] { Axes(a, hasDirections: false).values }

    /// Memory to work in.
    fileprivate struct Tools: Sendable { var band: Band<Element>, halves: BandHalves<Element>, mirrors: Mirrors<Element> }
}

extension Axes where Element: TiledElement {
    /// First all numbers that are neither on the diagonal nor next to it become zero. What is left is solved half by half. And then the axes are turned back.
    mutating func takeApart(_ a: MatrixSpan<Element>) {
        let n = values.count, scale = a.scale()
        if scale.isNaN { for i in values.indices { values[i] = .nan }; for i in directions.indices { directions[i] = .nan }; return }
        let side = hasDirections ? n : 0
        var tools = tools.take() ?? Tools(band: Band(size: n), halves: BandHalves(size: n, hasAxes: hasDirections), mirrors: Mirrors(length: side, width: side))
        defer { self.tools = tools }
        tools.band.take(a, scale: scale, &tools.halves.values, &tools.halves.beside)
        tools.halves.solve()
        let order = tools.halves.order, whole = tools.band.whole
        for i in 0..<n { values[i] = Element(tools.halves.values[order[i]]) * scale }
        if !hasDirections { return }
        var x = tools.halves.axes.taken(order)
        do { var all = x.mutableSpan; tools.mirrors.reflect(&all, whole, all: MatrixSpan(tools.band.all.span, whole), tools.band.shares.span, from: 1, isBackward: true) }
        do { var out = directions.mutableSpan; out.turn(MatrixSpan(x.span, whole), to: Part(rows: n, columns: n, stride: n)) }
        tools.halves.axes.giveBack(&x)
    }
}

/// A symmetric matrix whose numbers all lie on the diagonal and next to it, and the mirrors that have made one of another matrix.
struct Band<Element: MatrixElement>: Sendable {
    let size: Int
    /// A mirror in each row, which begins right of the diagonal. What is before that are zeros, back to where its sixty-four begin.
    var all: Room<Element>
    var shares: [Element]
    /// The last mirrors `v` and what they do, `w`, which the matrix doesn't know of yet: it still has to lose vᵀ · w + wᵀ · v. So there is a stack of v, w, v, w …, and another one of w, v, w, v …
    private var left: Room<Element>, right: Room<Element>
    private var row: Room<Element>, sums: Room<Element>, products: Room<Element>

    /// So many mirrors wait.
    private static var few: Int { 32 }

    init(size: Int) {
        self.size = size
        let stride = Room<Element>.stride(size)
        all = Room(size * stride); shares = [Element](repeating: 1, count: size)
        left = Room(2 * Self.few * stride); right = left
        row = Room(size); sums = row; products = Room(8 * Self.few + 32)
    }
    var whole: Part { Part(rows: size, columns: size, stride: Room<Element>.stride(size)) }
}

extension Band where Element: TiledElement {
    /// A mirror for each row makes zeros of all numbers but one, and the same one for its column. What both do to the rest of the matrix follows from the product of the matrix and the mirror.
    ///
    /// That product needs the whole matrix each time, and is nearly all there is to do. The matrix unit reads the second cache several times as fast as a core does, so it does that, and a core does only what belongs to one row.
    mutating func take(_ a: MatrixSpan<Element>, scale: Element, _ diagonal: inout [Double], _ beside: inout [Double]) {
        let n = size, whole = whole, few = Self.few, half = 128 / MemoryLayout<Element>.stride
        var a0 = all.taken(), a1 = left.taken(), a2 = right.taken(), a3 = row.taken(), a4 = sums.taken(), a5 = products.taken()
        defer { (all, left, right, row, sums, products) = (a0, a1, a2, a3, a4, a5) }
        var m = a0.mutableSpan, left = a1.mutableSpan, right = a2.mutableSpan, row = a3.mutableSpan, sums = a4.mutableSpan
        m.turn(a, to: whole); m.mirror(whole)
        if scale != 1 { for r in 0..<n { m.scale(whole.row(r), by: 1 / scale) } }
        for start in stride(from: 0, to: n, by: few) {
            let end = min(start + few, n)
            for k in start..<end {
                // The row as the mirrors before have left it.
                let known = 2 * (k - start)
                row.put(1, times: m.span.extracting(whole[k, k]..<whole[k, n]), to: k)
                if known > 0 {
                    let numbers = InlineArray<64, Element> { $0 < known ? right.span[whole[$0, k]] : 0 }
                    row.add(numbers.span.extracting(first: known), times: MatrixSpan(left.span, whole[0..<known, k..<n]), to: k, .minus)
                }
                diagonal[k] = Double(row[k])
                let next = k + 1
                if next == n { beside[k] = 0; break }
                let (share, length) = row.takeMirror(next..<n)
                beside[k] = Double(length); shares[k] = share
                // Everything that is read or written by the matrix unit begins where a line of the cache does. What is there before the mirror are zeros.
                let from = next / half * half, wide = from..<n
                for i in from..<next { row[i] = 0 }
                for i in min(k / Mirrors<Element>.together * Mirrors<Element>.together, from)..<next { m[whole[k, i]] = 0 }
                let v = row.span.extracting(wide)
                m.put(1, times: row.span.extracting(next..<n), to: whole[k, next])
                sums.add(row.span.extracting(next..<n), times: MatrixSpan(m.span, whole[next..<n, wide]), to: from, .fresh)
                if known > 0 {
                    var numbers = InlineArray<64, Element>(repeating: 0)
                    do { var out = numbers.mutableSpan; out.put(productsOf: MatrixSpan(right.span, whole[0..<known, wide]), v, at: 0, room: &a5) }
                    sums.add(numbers.span.extracting(first: known), times: MatrixSpan(left.span, whole[0..<known, wide]), to: from, .minus)
                }
                sums.scale(next..<n, by: share)
                sums.add(-share / 2 * sums.span.product(next, of: row.span.extracting(next..<n)), times: row.span.extracting(next..<n), to: next)
                left.put(1, times: v, to: whole[known, from]); left.put(1, times: sums.span.extracting(wide), to: whole[known + 1, from])
                right.put(1, times: sums.span.extracting(wide), to: whole[known, from]); right.put(1, times: v, to: whole[known + 1, from])
            }
            if end == n { break }
            m.add(turned: MatrixSpan(left.span, whole[0..<2 * few, end..<n]), MatrixSpan(right.span, whole[0..<2 * few, end..<n]), to: whole[both: end..<n], .minus)
        }
    }
}

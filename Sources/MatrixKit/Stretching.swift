// MatrixKit/Stretching.swift
// What any matrix does to directions: its singular values, and the vectors that belong to them.

/// What any matrix does: it takes directions that are at right angles, stretches them, and lays them along others that are so too. That is its singular value decomposition.
///
///     let all = Stretching(pictures.span)
///     all.values.prefix(20)                              // what most of it can be made of
///
/// If only the values matter, ``values(of:)`` is some times as fast.
public struct Stretching<Element: MatrixElement>: Sendable {
    public let rows: Int, columns: Int
    /// How much, from the most to the least. There are as many as there are rows or columns, whichever are fewer.
    public fileprivate(set) var values: [Element]
    /// Where it lays each: as many numbers as the matrix has rows.
    public fileprivate(set) var to: [Element]
    /// Which directions it takes: as many numbers as the matrix has columns.
    public fileprivate(set) var from: [Element]
    private let hasDirections: Bool
    private var tools: Tools?

    public init(_ a: MatrixSpan<Element>) { self.init(a, hasDirections: true) }
    private init(_ a: MatrixSpan<Element>, hasDirections: Bool) {
        (rows, columns) = (a.rows, a.columns)
        self.hasDirections = hasDirections
        let n = min(rows, columns)
        values = [Element](repeating: 0, count: n)
        to = [Element](repeating: 0, count: hasDirections ? n * rows : 0); from = [Element](repeating: 0, count: hasDirections ? n * columns : 0)
        update(a)
        tools = nil
    }
    /// Does the same with another matrix of the same size. From the second time on, that takes no new memory.
    public mutating func update(_ a: MatrixSpan<Element>) {
        precondition(a.rows == rows && a.columns == columns, "The matrix has another size")
        if !values.isEmpty { Element._takeApart(a, into: &self) }
    }
    /// Only how much it stretches, from the most to the least.
    public static func values(of a: MatrixSpan<Element>) -> [Element] { Stretching(a, hasDirections: false).values }

    /// How many directions don't get lost.
    public var rank: Int { values.count { $0 > (values.first ?? 0) * .ulpOfOne * Element(max(rows, columns)) } }
    /// The matrix that undoes as much as can be undone: one row after another, as many as the first had columns.
    public var inverse: [Element] {
        let known = rank
        let left = [Element](capacity: columns * known) { all in for c in 0..<columns { for k in 0..<known { all.append(from[k * columns + c] / values[k]) } } }
        var all = [Element](repeating: 0, count: rows * columns), out = all.mutableSpan
        if known > 0 { out.add(product: MatrixSpan(left.span, rows: columns, columns: known), MatrixSpan(to.span, rows: known, columns: rows)) }
        return all
    }

    /// Memory to work in.
    fileprivate struct Tools: Sendable {
        var stairs: Stairs<Element>, halves: StairHalves<Element>, mirrors: Mirrors<Element>
        /// Makes a square of a matrix that isn't one.
        var high: QR<Element>?
        /// The matrix with its rows as columns, if it has more columns than rows, and its directions if they are longer than there are of them.
        var turned: Room<Element>, long: Room<Element>
    }
}

extension Stretching where Element: TiledElement {
    /// Mirrors on both sides leave numbers only on the diagonal and right of it. What is left is solved half by half. And then the directions are turned back.
    mutating func takeApart(_ a: MatrixSpan<Element>) {
        let n = values.count, m = max(rows, columns), isWide = columns > rows, side = hasDirections ? n : 0
        var tools = tools.take() ?? Tools(stairs: Stairs(size: n, hasMirrors: hasDirections), halves: StairHalves(size: n, hasDirections: hasDirections), mirrors: Mirrors(length: side, width: side),
                                          turned: Room(isWide ? columns * Room<Element>.stride(rows) : 0), long: Room(m > n && hasDirections ? m * Room<Element>.stride(n) : 0))
        defer { self.tools = tools }
        if m == n { stretch(a, &tools) } else if !isWide { stretch(high: a, &tools) } else {
            let part = Part(rows: m, columns: n, stride: Room<Element>.stride(n))
            var room = tools.turned.taken()
            do { var out = room.mutableSpan; out.turn(a, to: part) }
            swap(&to, &from)
            stretch(high: MatrixSpan(room.span, part), &tools)
            swap(&to, &from)
            tools.turned = room
        }
    }
    private mutating func stretch(high a: MatrixSpan<Element>, _ tools: inout Tools) {
        var high = tools.high.take() ?? QR(rows: a.rows, columns: a.columns)
        high.takeApart(a)
        tools.high = high
        stretch(MatrixSpan(high.upper.span, rows: a.columns, columns: a.columns), &tools)
    }
    private mutating func stretch(_ a: MatrixSpan<Element>, _ tools: inout Tools) {
        let n = values.count, scale = a.scale()
        if scale.isNaN { for i in values.indices { values[i] = .nan }; for i in to.indices { to[i] = .nan }; for i in from.indices { from[i] = .nan }; return }
        tools.stairs.take(a, scale: scale, &tools.halves.values, &tools.halves.beside)
        tools.halves.solve()
        let order = [Int](tools.halves.order.reversed()), whole = tools.stairs.whole
        for i in 0..<n { values[i] = Element(tools.halves.values[order[i]]) * scale }
        if !hasDirections { return }
        do {
            var x = tools.halves.from.taken(order)
            do { var all = x.mutableSpan; tools.mirrors.reflect(&all, whole, all: MatrixSpan(tools.stairs.right.span, whole), tools.stairs.rightShares.span, from: 1, isBackward: true) }
            do { var out = from.mutableSpan; out.turn(MatrixSpan(x.span, whole), to: Part(rows: n, columns: n, stride: n)) }
            tools.halves.from.giveBack(&x)
        }
        var x = tools.halves.to.taken(order)
        do { var all = x.mutableSpan; tools.mirrors.reflect(&all, whole, all: MatrixSpan(tools.stairs.left.span, whole), tools.stairs.leftShares.span, from: 0, isBackward: true) }
        if var high = tools.high.take() {
            let m = high.rows, part = Part(rows: m, columns: n, stride: whole.stride)
            var long = tools.long.taken()
            do { var all = long.mutableSpan; all.put(MatrixSpan(x.span, whole), to: part[0..<n, 0..<n]); for r in n..<m { for i in part.row(r) { all[i] = 0 } }; high.layAlong(&all, part, isGrowing: false) }
            do { var out = to.mutableSpan; out.turn(MatrixSpan(long.span, part), to: Part(rows: n, columns: m, stride: m)) }
            tools.long = long; tools.high = high
        } else { var out = to.mutableSpan; out.turn(MatrixSpan(x.span, whole), to: Part(rows: n, columns: n, stride: n)) }
        tools.halves.to.giveBack(&x)
    }
}

/// A square matrix whose numbers all lie on the diagonal and right of it, and the mirrors on both sides that have made one of another matrix.
struct Stairs<Element: MatrixElement>: Sendable {
    let size: Int
    /// The mirrors for the columns, one in each row, and those for the rows, which begin one place later. Before that are zeros, back to where sixty-four of them begin.
    private(set) var left: Room<Element>, right: Room<Element>
    private(set) var leftShares: [Element], rightShares: [Element]
    private let hasMirrors: Bool
    /// What the matrix doesn't know of yet: it still has to lose downᵀ · across. Down are the mirrors of the columns and what those of the rows do to them, in turn, and across the other way around.
    private var down: Room<Element>, across: Room<Element>
    /// The next columns, as rows.
    private var panel: Room<Element>
    private var line: Room<Element>, sums: Room<Element>, products: Room<Element>

    /// So many mirrors of each kind wait.
    private static var few: Int { 32 }

    init(size: Int, hasMirrors: Bool) {
        self.size = size; self.hasMirrors = hasMirrors
        let stride = Room<Element>.stride(size)
        right = Room(size * stride); left = Room(hasMirrors ? size * stride : 0)
        leftShares = [Element](repeating: 1, count: size); rightShares = leftShares
        down = Room(2 * Self.few * stride); across = down; panel = Room(Self.few * stride)
        line = Room(size); sums = line; products = Room(4 * max(size, 2 * Self.few) + 32)
    }
    var whole: Part { Part(rows: size, columns: size, stride: Room<Element>.stride(size)) }
}

extension Stairs where Element: TiledElement {
    /// A mirror for a column, then one for a row, and so on. Each has to know what those before did to its numbers, and what it does to all others follows from a product with the whole matrix.
    ///
    /// These two products are nearly all there is to do. As for ``Band``, the matrix unit makes them, and a core does what belongs to one row or column.
    mutating func take(_ a: MatrixSpan<Element>, scale: Element, _ diagonal: inout [Double], _ beside: inout [Double]) {
        let n = size, whole = whole, few = Self.few, half = 128 / MemoryLayout<Element>.stride, together = Mirrors<Element>.together
        var a0 = right.taken(), a1 = left.taken(), a2 = down.taken(), a3 = across.taken(), a4 = panel.taken(), a5 = line.taken(), a6 = sums.taken(), a7 = products.taken()
        defer { (right, left, down, across, panel, line, sums, products) = (a0, a1, a2, a3, a4, a5, a6, a7) }
        var m = a0.mutableSpan, left = a1.mutableSpan, down = a2.mutableSpan, across = a3.mutableSpan, panel = a4.mutableSpan, line = a5.mutableSpan, sums = a6.mutableSpan
        var numbers = InlineArray<64, Element>(repeating: 0)
        m.put(a, to: whole)
        if scale != 1 { for r in 0..<n { m.scale(whole.row(r), by: 1 / scale) } }
        for start in stride(from: 0, to: n, by: few) {
            let end = min(start + few, n)
            panel.turn(MatrixSpan(m.span, whole[start..<n, start..<end]), to: whole[0..<end - start, start..<n])
            for k in start..<end {
                let known = 2 * (k - start), next = k + 1, from = k / half * half
                // The column as the mirrors before have left it.
                line.put(1, times: panel.span.extracting(whole[k - start, k]..<whole[k - start, n]), to: k)
                if known > 0 {
                    for i in 0..<known { numbers[i] = across[whole[i, k]] }
                    line.add(numbers.span.extracting(first: known), times: MatrixSpan(down.span, whole[0..<known, k..<n]), to: k, .minus)
                }
                let (share, length) = line.takeMirror(k..<n)
                diagonal[k] = Double(length); leftShares[k] = share
                if hasMirrors {
                    for i in min(k / together * together, from)..<k { left[whole[k, i]] = 0 }
                    left.put(1, times: line.span.extracting(k..<n), to: whole[k, k])
                }
                if next == n { beside[k] = 0; break }
                // What it does to all columns after it.
                let after = next / half * half, wide = after..<n
                for i in from..<k { line[i] = 0 }
                sums.add(line.span.extracting(k..<n), times: MatrixSpan(m.span, whole[k..<n, wide]), to: after, .fresh)
                if known > 0 {
                    do { var out = numbers.mutableSpan; out.put(productsOf: MatrixSpan(down.span, whole[0..<known, from..<n]), line.span.extracting(from..<n), at: 0, room: &a7) }
                    sums.add(numbers.span.extracting(first: known), times: MatrixSpan(across.span, whole[0..<known, wide]), to: after, .minus)
                }
                sums.scale(wide, by: share)
                down.put(1, times: line.span.extracting(from..<n), to: whole[known, from]); across.put(1, times: sums.span.extracting(wide), to: whole[known, after])
                // And the same for the row.
                line.put(1, times: m.span.extracting(whole[k, next]..<whole[k, n]), to: next)
                for i in 0...known { numbers[i] = down[whole[i, k]] }
                line.add(numbers.span.extracting(first: known + 1), times: MatrixSpan(across.span, whole[0..<known + 1, next..<n]), to: next, .minus)
                let (other, width) = line.takeMirror(next..<n)
                beside[k] = Double(width); rightShares[k] = other
                if hasMirrors {
                    for i in min(k / together * together, after)..<next { m[whole[k, i]] = 0 }
                    m.put(1, times: line.span.extracting(next..<n), to: whole[k, next])
                }
                for i in after..<next { line[i] = 0; sums[i] = 0 }
                sums.put(productsOf: MatrixSpan(m.span, whole[next..<n, wide]), line.span.extracting(wide), at: next, room: &a7)
                do { var out = numbers.mutableSpan; out.put(productsOf: MatrixSpan(across.span, whole[0..<known + 1, wide]), line.span.extracting(wide), at: 0, room: &a7) }
                sums.add(numbers.span.extracting(first: known + 1), times: MatrixSpan(down.span, whole[0..<known + 1, wide]), to: after, .minus)
                sums.scale(wide, by: other)
                down.put(1, times: sums.span.extracting(wide), to: whole[known + 1, after]); across.put(1, times: line.span.extracting(wide), to: whole[known + 1, after])
            }
            if end == n { break }
            m.add(turned: MatrixSpan(down.span, whole[0..<2 * few, end..<n]), MatrixSpan(across.span, whole[0..<2 * few, end..<n]), to: whole[end..<n, end..<n], .minus)
        }
    }
}

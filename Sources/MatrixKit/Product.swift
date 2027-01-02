// MatrixKit/Product.swift
// Products of matrices: with the matrix unit where there is one and enough to do, else with the vectors that every processor has.
//
// Everything here is the same product: the left matrix turned, times the right one. Each row of the left and the row of the right beside it are one step, and a step adds the products of all of their numbers to the
// result. So both are read row by row, as they lie in memory. For a left one that isn't meant turned, its columns are laid out as rows first.

import CMatrix

extension MutableSpan where Element: MatrixElement {
    /// Adds the product of two matrices to the numbers here, one row after another.
    ///
    /// It runs on the core that calls it. Cores share one matrix unit with their neighbours, but each unit has neighbours of its own, so a large product is quicker if several tasks each make some of its rows:
    ///
    ///     sums.concurrentForEach(partsOf: 64 * n) { place, rows in
    ///         let top = place.lowerBound / n
    ///         rows.add(product: a[top..<top + rows.count / n, 0..<n], b)
    ///     }
    /// - Parameters:
    ///   - stride: How many numbers lie between the beginnings of two rows, if that is more than a row has.
    ///   - engine: What multiplies if there is enough to do, for tasks that leave the matrix unit to another one. If the processor doesn't have it, its vectors do it.
    public mutating func add(product a: MatrixSpan<Element>, _ b: MatrixSpan<Element>, stride: Int? = nil, engine: MatrixEngine = Element.bestEngine) { take(a, b, stride ?? b.columns, isMinus: false, engine) }
    /// The same with the rows of the left one as columns. That is the quickest product there is, as both are read along their rows.
    ///
    ///     squares.add(product: a.transposed, a)
    public mutating func add(product a: TransposedMatrixSpan<Element>, _ b: MatrixSpan<Element>, stride: Int? = nil, engine: MatrixEngine = Element.bestEngine) { take(a, b, stride ?? b.columns, isMinus: false, engine) }

    fileprivate mutating func take(_ a: MatrixSpan<Element>, _ b: MatrixSpan<Element>, _ stride: Int, isMinus: Bool, _ engine: MatrixEngine) {
        check(a.rows, a.columns, b, stride)
        if a.rows == 0 || b.columns == 0 || a.columns == 0 { return }
        Element._add(a, b, to: &self, stride: stride, isMinus: isMinus, engine: engine == Element.bestEngine ? engine : .vectors)
    }
    fileprivate mutating func take(_ a: TransposedMatrixSpan<Element>, _ b: MatrixSpan<Element>, _ stride: Int, isMinus: Bool, _ engine: MatrixEngine) {
        check(a.rows, a.columns, b, stride)
        if a.rows == 0 || b.columns == 0 || a.columns == 0 { return }
        Element._add(turned: a.transposed, b, to: &self, stride: stride, isMinus: isMinus, engine: engine == Element.bestEngine ? engine : .vectors)
    }
    private func check(_ rows: Int, _ inner: Int, _ b: MatrixSpan<Element>, _ stride: Int) {
        precondition(inner == b.rows, "The left one needs as many columns as the right one has rows")
        precondition(stride >= b.columns && (rows == 0 || (rows - 1) * stride + b.columns <= count), "There is no room for the product")
    }
}
extension MutableMatrixSpan {
    /// Adds the product of two matrices. See ``Swift/MutableSpan/add(product:_:stride:engine:)``.
    public mutating func add(product a: MatrixSpan<Element>, _ b: MatrixSpan<Element>, engine: MatrixEngine = Element.bestEngine) { fits(a.rows, b); numbers.take(a, b, stride, isMinus: false, engine) }
    public mutating func add(product a: TransposedMatrixSpan<Element>, _ b: MatrixSpan<Element>, engine: MatrixEngine = Element.bestEngine) { fits(a.rows, b); numbers.take(a, b, stride, isMinus: false, engine) }
    /// Takes the product of two matrices away.
    public mutating func subtract(product a: MatrixSpan<Element>, _ b: MatrixSpan<Element>, engine: MatrixEngine = Element.bestEngine) { fits(a.rows, b); numbers.take(a, b, stride, isMinus: true, engine) }
    public mutating func subtract(product a: TransposedMatrixSpan<Element>, _ b: MatrixSpan<Element>, engine: MatrixEngine = Element.bestEngine) { fits(a.rows, b); numbers.take(a, b, stride, isMinus: true, engine) }
    private func fits(_ rows: Int, _ b: MatrixSpan<Element>) { precondition(rows == self.rows && b.columns == columns, "The product has another size") }
}

extension MutableSpan where Element: TiledElement {
    /// Adds a · b.
    mutating func add(_ a: MatrixSpan<Element>, _ b: MatrixSpan<Element>, stride: Int, _ way: Way = [], engine: MatrixEngine = Element.bestEngine) {
        let work = a.rows * b.columns * a.columns
        if engine != .vectors && work >= Tile<Element>.many && addDeep(a, isTurned: false, b, stride, way, isLaid: work >= (engine == .sme ? Tile<Element>.manyLaid : Tile<Element>.manyLaidOlder)) { return }
        addTiles(a, isTurned: false, b, stride, way, work)
    }
    /// Some steps after the other, and some rows, so that what they need stays in the second cache. The rows of the left one are laid out as columns, or if they are that already, brought together.
    /// - Parameter isLaid: Whether the rows of the right one are brought together too. Where they are far apart, many of them want the same places in the cache.
    private mutating func addDeep(_ a: MatrixSpan<Element>, isTurned: Bool, _ b: MatrixSpan<Element>, _ stride: Int, _ way: Way, isLaid: Bool) -> Bool {
        let w = Tile<Element>.lanes, all = isTurned ? a.columns : a.rows, deep = min(Tile<Element>.deep, b.rows), high = min(Tile<Element>.high, all), side = Room<Element>.stride(b.columns)
        var near = Room<Element>((high + w - 1) / w * w * deep), laid = Room<Element>(isLaid ? deep * side : 0), way = way
        for z in Swift.stride(from: 0, to: b.rows, by: deep) {
            let steps = min(deep, b.rows - z), some = b[z..<z + steps, 0..<b.columns]
            if isLaid { var out = laid.mutableSpan; out.lay(some, stride: side) }
            for top in Swift.stride(from: 0, to: all, by: high) {
                let rows = min(high, all - top), wide = (rows + w - 1) / w * w
                do {
                    var out = near.mutableSpan
                    if isTurned { out.lay(a[z..<z + steps, top..<top + rows], stride: wide) } else {
                        if !Element.unitTurn(a.numbers.extracting(droppingFirst: top * a.stride + z), &out, matrix_work(rows, steps, steps: 1, left: (a.stride, 0), right: (0, w * steps), stride: w)) { return false }
                    }
                }
                var part = _mutatingExtracting(droppingFirst: top * stride)
                let left = isTurned ? (step: wide, group: w) : (step: w, group: w * steps)
                let isDone = isLaid ? Element.unitProduct(near.span, laid.span, &part, matrix_work(rows, b.columns, steps: steps, left: left, right: (side, 4 * w), stride: stride, way))
                                    : Element.unitProduct(near.span, some.numbers, &part, matrix_work(rows, b.columns, steps: steps, left: left, right: (b.stride, 4 * w), stride: stride, way))
                if !isDone { return false }
            }
            way.remove(.fresh)
        }
        return true
    }
    /// Brings rows together.
    private mutating func lay(_ a: MatrixSpan<Element>, stride: Int) {
        if !Element.unitCopy(a.numbers, &self, matrix_work(a.rows, a.columns, steps: 1, left: (a.stride, 0), right: (0, 0), stride: stride)) { put(a, to: Part(rows: a.rows, columns: a.columns, stride: stride)) }
    }
    /// Adds aᵀ · b.
    mutating func add(turned a: MatrixSpan<Element>, _ b: MatrixSpan<Element>, stride: Int, _ way: Way = [], engine: MatrixEngine = Element.bestEngine) {
        let work = a.rows * b.columns * a.columns
        if engine != .vectors && work >= Tile<Element>.many {
            let w = Tile<Element>.lanes
            if work >= Tile<Element>.manyLaid && !way.contains(.upper) { if addDeep(a, isTurned: true, b, stride, way, isLaid: true) { return } }
            else if Element.unitProduct(a.numbers, b.numbers, &self, matrix_work(a.columns, b.columns, steps: a.rows, left: (a.stride, w), right: (b.stride, 4 * w), stride: stride, way)) { return }
        }
        addTiles(a, isTurned: true, b, stride, way, work)
    }
    /// The same for a part of the matrix here.
    mutating func add(turned a: MatrixSpan<Element>, _ b: MatrixSpan<Element>, to c: Part, _ way: Way = []) {
        if a.rows == 0 || c.isEmpty { return }
        precondition(a.rows == b.rows && a.columns == c.rows && b.columns == c.columns, "They fit each other")
        var out = _mutatingExtracting(droppingFirst: c.at)
        out.add(turned: a, b, stride: c.stride, way)
    }
    /// The same for a left one from elsewhere, and a right one that is a part of the same matrix as the result.
    mutating func add(turned a: MatrixSpan<Element>, _ b: Part, to c: Part, _ way: Way = []) {
        if a.rows == 0 || c.isEmpty { return }
        precondition(a.rows == b.rows && a.columns == c.rows && b.columns == c.columns, "They fit each other")
        if Element.bestEngine != .vectors && a.rows * c.rows * c.columns >= Tile<Element>.many {
            let w = Tile<Element>.lanes
            if Element.unitProduct(a.numbers, beside: &self, b.at, c.at, matrix_work(c.rows, c.columns, steps: a.rows, left: (a.stride, w), right: (b.stride, 4 * w), stride: c.stride, way)) { return }
        }
        let right = span.copied(b)
        var out = _mutatingExtracting(droppingFirst: c.at)
        out.addTiles(a, isTurned: true, MatrixSpan(right.span, rows: b.rows, columns: b.columns), c.stride, way, a.rows * c.rows * c.columns)
    }
    /// The same for three parts of one matrix.
    mutating func add(turned a: Part, _ b: Part, to c: Part, _ way: Way = []) {
        if a.rows == 0 || c.isEmpty { return }
        precondition(a.rows == b.rows && a.columns == c.rows && b.columns == c.columns, "They fit each other")
        if Element.bestEngine != .vectors && a.rows * c.rows * c.columns >= Tile<Element>.many {
            let w = Tile<Element>.lanes
            if Element.unitProduct(within: &self, a.at, b.at, c.at, matrix_work(c.rows, c.columns, steps: a.rows, left: (a.stride, w), right: (b.stride, 4 * w), stride: c.stride, way)) { return }
        }
        let left = span.copied(a)
        add(turned: MatrixSpan(left.span, rows: a.rows, columns: a.columns), b, to: c, way)
    }

    /// The product for processors without a matrix unit.
    private mutating func addTiles(_ a: MatrixSpan<Element>, isTurned: Bool, _ b: MatrixSpan<Element>, _ stride: Int, _ way: Way, _ work: Int) {
        let rows = isTurned ? a.columns : a.rows, columns = b.columns, inner = b.rows, sign: Element = way.contains(.minus) ? -1 : 1
        if way.contains(.fresh) { for r in 0..<rows { for x in r * stride..<r * stride + columns { self[x] = 0 } } }
        // For few numbers, putting them in order takes longer than the product.
        if work <= Tile<Element>.few {
            for y in 0..<rows {
                let first = way.contains(.upper) ? min(y, columns) : 0
                for z in 0..<inner { addRow(b.numbers.extracting(droppingFirst: z * b.stride + first), sign * (isTurned ? a[z, y] : a[y, z]), to: y * stride + first..<y * stride + columns) }
            }
            return
        }
        let tile = Tile<Element>()
        var left: [Element] = [], right: [Element] = [], sums = [Element](repeating: 0, count: tile.rows * tile.columns)
        for z in Swift.stride(from: 0, to: inner, by: tile.depth) {
            // The numbers in the order in which they are needed, so that they come out of the cache one after another.
            let steps = min(tile.depth, inner - z)
            b.lay(&right, z..<z + steps, 0..<columns, tile.columns)
            for top in Swift.stride(from: 0, to: rows, by: tile.height) {
                let high = min(tile.height, rows - top)
                if isTurned { a.lay(&left, z..<z + steps, top..<top + high, tile.rows) } else { a.stand(&left, top..<top + high, z..<z + steps, tile.rows) }
                var x = 0
                while x < columns {
                    let side = right.span.extracting(droppingFirst: x * steps).extracting(first: steps * tile.columns)
                    var y = 0
                    while y < high && (!way.contains(.upper) || top + y < x + tile.columns) {
                        tile.multiply(left.span.extracting(droppingFirst: y * steps).extracting(first: steps * tile.rows), side, &sums)
                        for r in 0..<min(tile.rows, high - y) {
                            let from = (top + y + r) * stride + x
                            addRow(sums.span.extracting(droppingFirst: r * tile.columns), sign, to: from..<from + min(tile.columns, columns - x))
                        }
                        y += tile.rows
                    }
                    x += tile.columns
                }
            }
        }
    }
    /// Adds a multiple of some numbers.
    @inline(__always) private mutating func addRow(_ more: Span<Element>, _ k: Element, to place: Range<Int>) {
        typealias V = Element.Vector
        var row = _mutatingExtracting(place), out = row.mutableBytes, i = 0
        let more = more.bytes, size = MemoryLayout<Element>.stride, whole = place.count * size
        while i + 32 <= whole {
            out.storeBytes(of: out.bytes.load(fromByteOffset: i, as: V.self).addingProduct(more.load(fromByteOffset: i, as: V.self), k), toByteOffset: i, as: V.self)
            i += 32
        }
        while i < whole { out.storeBytes(of: out.bytes.load(fromByteOffset: i, as: Element.self).addingProduct(more.load(fromByteOffset: i, as: Element.self), k), toByteOffset: i, as: Element.self); i += size }
    }
}

extension MatrixSpan where Element: TiledElement {
    /// Lays rows side by side, `wide` numbers of each. Where there are none left, zeros.
    @inline(__always) fileprivate func lay(_ to: inout [Element], _ part: Range<Int>, _ along: Range<Int>, _ wide: Int) {
        typealias V = Element.Vector
        let count = (along.count + wide - 1) / wide * wide * part.count, size = MemoryLayout<Element>.stride
        if to.count != count { to = [Element](repeating: 0, count: count) }
        var span = to.mutableSpan, out = span.mutableBytes, at = 0
        for x in Swift.stride(from: 0, to: along.count, by: wide) {
            let some = min(wide, along.count - x) * size
            for z in part {
                let from = numbers.extracting(droppingFirst: z * stride + along.lowerBound + x).bytes
                var i = 0
                while i + 32 <= some { out.storeBytes(of: from.load(fromByteOffset: i, as: V.self), toByteOffset: at + i, as: V.self); i += 32 }
                while i < wide * size { let value: Element = i < some ? from.load(fromByteOffset: i, as: Element.self) : 0; out.storeBytes(of: value, toByteOffset: at + i, as: Element.self); i += size }
                at += wide * size
            }
        }
    }
    /// The same for columns: `high` numbers of each.
    @inline(__always) fileprivate func stand(_ to: inout [Element], _ part: Range<Int>, _ along: Range<Int>, _ high: Int) {
        let count = (part.count + high - 1) / high * high * along.count, size = MemoryLayout<Element>.stride
        if to.count != count { to = [Element](repeating: 0, count: count) }
        var span = to.mutableSpan, out = span.mutableBytes
        for top in Swift.stride(from: 0, to: part.count, by: high) {
            let there = min(high, part.count - top)
            var y = 0
            // Four rows and four columns at a time change places.
            while y + 4 <= there {
                let from = numbers.extracting(droppingFirst: (part.lowerBound + top + y) * stride + along.lowerBound).bytes, step = stride * size
                var x = 0
                while x + 4 <= along.count {
                    let all = fourByFour { from.load(fromByteOffset: $0 * step + x * size, as: Element.Four.self) }
                    for i in 0..<4 { out.storeBytes(of: all[i], toByteOffset: (top * along.count + (x + i) * high + y) * size, as: Element.Four.self) }
                    x += 4
                }
                while x < along.count {
                    let to = (top * along.count + x * high + y) * size
                    for r in 0..<4 { out.storeBytes(of: from.load(fromByteOffset: r * step + x * size, as: Element.self), toByteOffset: to + r * size, as: Element.self) }
                    x += 1
                }
                y += 4
            }
            while y < high {
                for x in 0..<along.count {
                    let value: Element = y < there ? self[part.lowerBound + top + y, along.lowerBound + x] : 0
                    out.storeBytes(of: value, toByteOffset: (top * along.count + x * high + y) * size, as: Element.self)
                }
                y += 1
            }
        }
    }
}

/// How much is multiplied at once.
struct Tile<Element: TiledElement> {
    /// How many numbers a vector of the newer unit has.
    @inline(__always) static var lanes: Int { 64 / MemoryLayout<Element>.stride }
    /// How many steps and how many rows of the left one fit into the second cache together with what is done with them.
    static var deep: Int { 4096 / MemoryLayout<Element>.stride }
    static var high: Int { 16 * lanes }
    /// Products up to this are made directly, and from this on with the matrix unit.
    static var few: Int { 12 * 12 * 12 }
    static var many: Int { 16 * 16 * 16 }
    /// From so many on, the right one is laid out anew.
    static var manyLaid: Int { 1024 * 1024 * 1024 }
    /// The older unit wants it sooner: it takes twice as long for what doesn't begin with a multiple of 64 bytes.
    static var manyLaidOlder: Int { 128 * 128 * 128 }
    /// And from so many on, a matrix times a vector.
    static var manyOnce: Int { 64 * 64 }
    /// And from so many on, to turn a matrix.
    static var manyTurned: Int { 16 * 16 }

    // Of a tile, and how many steps and rows are laid out at once.
    fileprivate let rows = 6, columns = 64 / MemoryLayout<Element>.stride, depth = 256, height = 480 / MemoryLayout<Element>.stride

    /// Sums of the products of columns and rows that lie one after another.
    @inline(__always) fileprivate func multiply(_ a: Span<Element>, _ b: Span<Element>, _ sums: inout [Element]) {
        typealias V = Element.Vector
        var out = sums.mutableSpan
        let left = a.bytes, right = b.bytes, size = MemoryLayout<Element>.stride
        var a0 = V(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0, e0 = a0, e1 = a0, f0 = a0, f1 = a0
        for k in 0..<a.count / 6 {
            let y0 = right.load(fromByteOffset: k * 64, as: V.self), y1 = right.load(fromByteOffset: k * 64 + 32, as: V.self)
            let x = left.load(fromByteOffset: k * 6 * size, as: Element.Four.self), v = left.load(fromByteOffset: (k * 6 + 4) * size, as: Element.self), w = left.load(fromByteOffset: (k * 6 + 5) * size, as: Element.self)
            a0.addProduct(y0, x.x); a1.addProduct(y1, x.x); b0.addProduct(y0, x.y); b1.addProduct(y1, x.y)
            c0.addProduct(y0, x.z); c1.addProduct(y1, x.z); d0.addProduct(y0, x.w); d1.addProduct(y1, x.w)
            e0.addProduct(y0, v); e1.addProduct(y1, v); f0.addProduct(y0, w); f1.addProduct(y1, w)
        }
        var bytes = out.mutableBytes
        let all: InlineArray<12, V> = [a0, a1, b0, b1, c0, c1, d0, d1, e0, e1, f0, f1]
        for i in 0..<12 { bytes.storeBytes(of: all[i], toByteOffset: i * 32, as: V.self) }
    }
}

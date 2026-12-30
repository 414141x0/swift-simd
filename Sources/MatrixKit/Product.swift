// MatrixKit/Product.swift
// Products of matrices: with the matrix unit where there is one and enough to do, else with the vectors that every processor has.

extension MutableSpan where Element: MatrixElement {
    /// Adds the product of two matrices to the numbers here, one row after another.
    ///
    /// It runs on the core that calls it. Processors have one matrix unit for some cores together, so more tasks at once make a large product
    /// little faster.
    /// - Parameters:
    ///   - stride: How many numbers lie between the beginnings of two rows, if that is more than a row has.
    ///   - engine: What multiplies if there is enough to do, for tasks that leave the matrix unit to another one. If the processor doesn't have it,
    ///     its vectors do it.
    public mutating func add(product a: MatrixSpan<Element>, _ b: MatrixSpan<Element>, stride: Int? = nil, engine: MatrixEngine = Element.bestEngine) {
        let stride = stride ?? b.columns
        precondition(a.columns == b.rows, "The left one needs as many columns as the right one has rows")
        precondition(stride >= b.columns && (a.rows == 0 || (a.rows - 1) * stride + b.columns <= count), "There is no room for the product")
        if a.rows == 0 || b.columns == 0 || a.columns == 0 { return }
        Element._add(a, b, to: &self, stride: stride, engine: engine == Element.bestEngine ? engine : .vectors)
    }
}

extension MutableSpan where Element: TiledElement {
    @inline(__always) mutating func addTiles(_ a: MatrixSpan<Element>, _ b: MatrixSpan<Element>, _ stride: Int, _ engine: MatrixEngine) {
        let rows = a.rows, columns = b.columns, work = rows * columns * a.columns
        if work <= Tile<Element>.few { return addDirectly(a, b, stride) }
        let tile = Tile<Element>(engine: work >= Tile<Element>.many ? engine : .vectors)
        var left: [Element] = [], right: [Element] = [], sums = [Element](repeating: 0, count: tile.rows * tile.columns)
        for z in Swift.stride(from: 0, to: a.columns, by: tile.depth) {
            // The numbers in the order in which they are needed, so that they come out of the cache one after another.
            let steps = min(tile.depth, a.columns - z)
            b.lay(&right, z..<z + steps, tile.columns)
            for top in Swift.stride(from: 0, to: rows, by: tile.height) {
                let high = min(tile.height, rows - top)
                a.stand(&left, top..<top + high, z..<z + steps, tile.rows)
                var x = 0
                while x < columns {
                    let side = right.span.extracting(droppingFirst: x * steps).extracting(first: steps * tile.columns)
                    var y = 0
                    while y < high {
                        tile.multiply(left.span.extracting(droppingFirst: y * steps).extracting(first: steps * tile.rows), side, &sums)
                        for r in 0..<min(tile.rows, high - y) {
                            let from = (top + y + r) * stride + x
                            addRow(sums.span.extracting(droppingFirst: r * tile.columns), 1, to: from..<from + min(tile.columns, columns - x))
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
    /// For few numbers, putting them in order takes longer than the product.
    @inline(__always) private mutating func addDirectly(_ a: MatrixSpan<Element>, _ b: MatrixSpan<Element>, _ stride: Int) {
        for y in 0..<a.rows {
            for z in 0..<a.columns { addRow(b.numbers.extracting(droppingFirst: z * b.stride), a[y, z], to: y * stride..<y * stride + b.columns) }
        }
    }
}

extension MatrixSpan where Element: TiledElement {
    /// Lays rows side by side, `wide` numbers of each. Where there are none left, zeros.
    @inline(__always) fileprivate func lay(_ to: inout [Element], _ part: Range<Int>, _ wide: Int) {
        typealias V = Element.Vector
        let count = (columns + wide - 1) / wide * wide * part.count, size = MemoryLayout<Element>.stride
        if to.count != count { to = [Element](repeating: 0, count: count) }
        var span = to.mutableSpan, out = span.mutableBytes, at = 0
        for x in Swift.stride(from: 0, to: columns, by: wide) {
            let some = min(wide, columns - x) * size
            for z in part {
                let from = numbers.extracting(droppingFirst: z * stride + x).bytes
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
                    func at(_ r: Int) -> SIMD4<Element> { from.load(fromByteOffset: r * step + x * size, as: Element.Four.self) }
                    func pair(_ a: SIMD2<Element>, _ b: SIMD2<Element>) -> SIMD4<Element> { SIMD4(lowHalf: a, highHalf: b) }
                    let a = at(0), b = at(1), c = at(2), d = at(3)
                    let ab = pair(a.evenHalf, b.evenHalf), cd = pair(c.evenHalf, d.evenHalf), ef = pair(a.oddHalf, b.oddHalf), gh = pair(c.oddHalf, d.oddHalf)
                    let all: InlineArray<4, SIMD4<Element>> = [pair(ab.evenHalf, cd.evenHalf), pair(ef.evenHalf, gh.evenHalf), pair(ab.oddHalf, cd.oddHalf), pair(ef.oddHalf, gh.oddHalf)]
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
private struct Tile<Element: TiledElement> {
    let engine: MatrixEngine, isUnit: Bool
    let rows: Int, columns: Int
    /// How many columns of the left one, and rows of the right one, fit into the first cache together with what is done with them.
    let depth: Int
    /// How many rows of the left one fit into the second.
    let height: Int
    /// Products up to this are made directly, and from this on with the matrix unit.
    static var few: Int { 12 * 12 * 12 }
    static var many: Int { 32 * 32 * 32 }

    @inline(__always) init(engine: MatrixEngine) {
        self.engine = engine; isUnit = engine != .vectors
        let wide = 32 / MemoryLayout<Element>.stride
        (rows, columns, depth, height) = isUnit ? (32, Element.unitColumns, 64 * wide, 64 * wide) : (6, 2 * wide, 256, 15 * wide)
    }

    /// Sums of the products of columns and rows that lie one after another.
    @inline(__always) func multiply(_ a: Span<Element>, _ b: Span<Element>, _ sums: inout [Element]) {
        typealias V = Element.Vector
        var out = sums.mutableSpan
        if isUnit {
            if Element.unitSums(a, b, &out, engine) { return }
            // Somebody above uses the unit. That is rare, and this is only right, not fast.
            for i in 0..<out.count { out[i] = 0 }
            for k in 0..<a.count / 32 { for r in 0..<32 { for c in 0..<columns { out[r * columns + c] += a[k * 32 + r] * b[k * columns + c] } } }
            return
        }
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

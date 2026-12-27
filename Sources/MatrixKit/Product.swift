// MatrixKit/Product.swift
// Products of matrices: with the matrix unit where there is one and enough to do, else with the vectors that every processor has.

import CMatrix

/// Asked for once.
private let hasUnit = matrix_has_unit()

extension MutableSpan<Float> {
    /// Adds the product of two matrices to the numbers here, one row after another.
    ///
    /// It runs on the core that calls it. Processors have one matrix unit for some cores together, so more tasks at once make a large product
    /// little faster.
    /// - Parameter stride: How many numbers lie between the beginnings of two rows, if that is more than a row has.
    public mutating func add(product a: MatrixSpan, _ b: MatrixSpan, stride: Int? = nil) {
        let rows = a.rows, columns = b.columns, stride = stride ?? columns
        precondition(a.columns == b.rows, "The left one needs as many columns as the right one has rows")
        precondition(stride >= columns && (rows == 0 || (rows - 1) * stride + columns <= count), "There is no room for the product")
        if rows == 0 || columns == 0 || a.columns == 0 { return }
        let work = rows * columns * a.columns
        if work <= Tile.few { return addDirectly(a, b, stride) }
        let tile = hasUnit && work >= Tile.many ? Tile.unit : Tile.vectors
        var left: [Float] = [], right: [Float] = [], sums = [Float](repeating: 0, count: tile.rows * tile.columns)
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
                            add(sums.span.extracting(droppingFirst: r * tile.columns), to: from..<from + min(tile.columns, columns - x))
                        }
                        y += tile.rows
                    }
                    x += tile.columns
                }
            }
        }
    }
    private mutating func add(_ more: Span<Float>, to place: Range<Int>) {
        var row = _mutatingExtracting(place), out = row.mutableBytes, i = 0
        let more = more.bytes
        while i + 8 <= place.count {
            out.storeBytes(of: out.bytes.load(fromByteOffset: i * 4, as: SIMD8<Float>.self) + more.load(fromByteOffset: i * 4, as: SIMD8<Float>.self), toByteOffset: i * 4, as: SIMD8<Float>.self)
            i += 8
        }
        while i < place.count { out.storeBytes(of: out.bytes.load(fromByteOffset: i * 4, as: Float.self) + more.load(fromByteOffset: i * 4, as: Float.self), toByteOffset: i * 4, as: Float.self); i += 1 }
    }
    /// For few numbers, putting them in order takes longer than the product.
    private mutating func addDirectly(_ a: MatrixSpan, _ b: MatrixSpan, _ stride: Int) {
        for y in 0..<a.rows {
            var row = _mutatingExtracting(y * stride..<y * stride + b.columns), out = row.mutableBytes
            for z in 0..<a.columns {
                let k = a[y, z], from = b.numbers.extracting(droppingFirst: z * b.stride * 4)
                var x = 0
                while x + 8 <= b.columns {
                    let sum = out.bytes.load(fromByteOffset: x * 4, as: SIMD8<Float>.self).addingProduct(from.load(fromByteOffset: x * 4, as: SIMD8<Float>.self), k)
                    out.storeBytes(of: sum, toByteOffset: x * 4, as: SIMD8<Float>.self)
                    x += 8
                }
                if x + 4 <= b.columns {
                    let sum = out.bytes.load(fromByteOffset: x * 4, as: SIMD4<Float>.self).addingProduct(from.load(fromByteOffset: x * 4, as: SIMD4<Float>.self), k)
                    out.storeBytes(of: sum, toByteOffset: x * 4, as: SIMD4<Float>.self)
                    x += 4
                }
                while x < b.columns { out.storeBytes(of: out.bytes.load(fromByteOffset: x * 4, as: Float.self) + k * from.load(fromByteOffset: x * 4, as: Float.self), toByteOffset: x * 4, as: Float.self); x += 1 }
            }
        }
    }
}

extension MatrixSpan {
    /// Lays rows side by side, `wide` numbers of each. Where there are none left, zeros.
    fileprivate func lay(_ to: inout [Float], _ part: Range<Int>, _ wide: Int) {
        let size = (columns + wide - 1) / wide * wide * part.count
        if to.count != size { to = [Float](repeating: 0, count: size) }
        var span = to.mutableSpan, out = span.mutableBytes, at = 0
        for x in Swift.stride(from: 0, to: columns, by: wide) {
            let some = min(wide, columns - x)
            for z in part {
                let from = numbers.extracting(droppingFirst: (z * stride + x) * 4)
                var i = 0
                while i + 8 <= some { out.storeBytes(of: from.load(fromByteOffset: i * 4, as: SIMD8<Float>.self), toByteOffset: (at + i) * 4, as: SIMD8<Float>.self); i += 8 }
                while i < wide { out.storeBytes(of: i < some ? from.load(fromByteOffset: i * 4, as: Float.self) : 0, toByteOffset: (at + i) * 4, as: Float.self); i += 1 }
                at += wide
            }
        }
    }
    /// The same for columns: `high` numbers of each.
    fileprivate func stand(_ to: inout [Float], _ part: Range<Int>, _ along: Range<Int>, _ high: Int) {
        let size = (part.count + high - 1) / high * high * along.count
        if to.count != size { to = [Float](repeating: 0, count: size) }
        var span = to.mutableSpan, out = span.mutableBytes
        for top in Swift.stride(from: 0, to: part.count, by: high) {
            var y = 0
            // Four rows and four columns at a time change places.
            while y + 4 <= min(high, part.count - top) {
                let row = (part.lowerBound + top + y) * stride
                func at(_ r: Int, _ x: Int) -> SIMD4<Float> { numbers.load(fromByteOffset: (row + r * stride + x) * 4, as: SIMD4<Float>.self) }
                var x = 0
                while x + 4 <= along.count {
                    let a = at(0, along.lowerBound + x), b = at(1, along.lowerBound + x), c = at(2, along.lowerBound + x), d = at(3, along.lowerBound + x)
                    func pair(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> SIMD4<Float> { SIMD4(lowHalf: a, highHalf: b) }
                    let ab = pair(a.evenHalf, b.evenHalf), cd = pair(c.evenHalf, d.evenHalf), ef = pair(a.oddHalf, b.oddHalf), gh = pair(c.oddHalf, d.oddHalf)
                    let all: InlineArray<4, SIMD4<Float>> = [pair(ab.evenHalf, cd.evenHalf), pair(ef.evenHalf, gh.evenHalf), pair(ab.oddHalf, cd.oddHalf), pair(ef.oddHalf, gh.oddHalf)]
                    for i in 0..<4 {
                        out.storeBytes(of: all[i], toByteOffset: ((top * along.count + (x + i) * high) + y) * 4, as: SIMD4<Float>.self)
                    }
                    x += 4
                }
                while x < along.count { for r in 0..<4 { out.storeBytes(of: self[part.lowerBound + top + y + r, along.lowerBound + x], toByteOffset: (top * along.count + x * high + y + r) * 4, as: Float.self) }; x += 1 }
                y += 4
            }
            while y < high {
                for x in 0..<along.count { out.storeBytes(of: top + y < part.count ? self[part.lowerBound + top + y, along.lowerBound + x] : 0, toByteOffset: (top * along.count + x * high + y) * 4, as: Float.self) }
                y += 1
            }
        }
    }
}

/// How much is multiplied at once.
private enum Tile {
    case unit, vectors
    /// Products up to this are made directly, and from this on with the matrix unit.
    static let few = 12 * 12 * 12, many = 32 * 32 * 32
    var rows: Int { self == .unit ? 32 : 6 }
    var columns: Int { self == .unit ? 32 : 16 }
    /// How many columns of the left one, and rows of the right one, fit into the first cache together with what is done with them.
    var depth: Int { self == .unit ? 512 : 256 }
    /// How many rows of the left one fit into the second.
    var height: Int { self == .unit ? 512 : 120 }

    /// Sums of the products of columns and rows that lie one after another.
    func multiply(_ a: Span<Float>, _ b: Span<Float>, _ sums: inout [Float]) {
        var out = sums.mutableSpan
        if self == .unit, matrix_unit_sums(a, b, &out) { return }
        if self == .unit {
            // Somebody above uses the unit. That is rare, and this is only right, not fast.
            for i in 0..<1024 { out[i] = 0 }
            for k in 0..<a.count / 32 { for r in 0..<32 { for c in 0..<32 { out[r * 32 + c] += a[k * 32 + r] * b[k * 32 + c] } } }
            return
        }
        let left = a.bytes, right = b.bytes
        var a0 = SIMD8<Float>(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0, e0 = a0, e1 = a0, f0 = a0, f1 = a0
        for k in 0..<a.count / 6 {
            let y0 = right.load(fromByteOffset: k * 64, as: SIMD8<Float>.self), y1 = right.load(fromByteOffset: k * 64 + 32, as: SIMD8<Float>.self)
            let x = left.load(fromByteOffset: k * 24, as: SIMD4<Float>.self), z = left.load(fromByteOffset: k * 24 + 16, as: SIMD2<Float>.self)
            a0.addProduct(y0, x.x); a1.addProduct(y1, x.x); b0.addProduct(y0, x.y); b1.addProduct(y1, x.y)
            c0.addProduct(y0, x.z); c1.addProduct(y1, x.z); d0.addProduct(y0, x.w); d1.addProduct(y1, x.w)
            e0.addProduct(y0, z.x); e1.addProduct(y1, z.x); f0.addProduct(y0, z.y); f1.addProduct(y1, z.y)
        }
        var bytes = out.mutableBytes
        let all: InlineArray<12, SIMD8<Float>> = [a0, a1, b0, b1, c0, c1, d0, d1, e0, e1, f0, f1]
        for i in 0..<12 { bytes.storeBytes(of: all[i], toByteOffset: i * 32, as: SIMD8<Float>.self) }
    }
}

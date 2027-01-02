// MatrixKit/Rows.swift
// What everything here does with rows: numbers that follow each other, some vectors at a time.

/// The columns of four rows of four numbers.
@inline(__always) func fourByFour<Element: TiledElement>(_ row: (Int) -> SIMD4<Element>) -> InlineArray<4, SIMD4<Element>> {
    func pair(_ a: SIMD2<Element>, _ b: SIMD2<Element>) -> SIMD4<Element> { SIMD4(lowHalf: a, highHalf: b) }
    let a = row(0), b = row(1), c = row(2), d = row(3)
    let ab = pair(a.evenHalf, b.evenHalf), cd = pair(c.evenHalf, d.evenHalf), ef = pair(a.oddHalf, b.oddHalf), gh = pair(c.oddHalf, d.oddHalf)
    return [pair(ab.evenHalf, cd.evenHalf), pair(ef.evenHalf, gh.evenHalf), pair(ab.oddHalf, cd.oddHalf), pair(ef.oddHalf, gh.oddHalf)]
}

extension MutableSpan where Element: TiledElement {
    /// Adds a multiple of some numbers to others of the same matrix.
    @inline(__always) mutating func add(_ k: Element, times from: Int, to: Int, _ count: Int) {
        typealias V = Element.Vector
        precondition(from + count <= to || to + count <= from || count == 0, "they don't overlap")
        let size = MemoryLayout<Element>.stride, whole = count * size, a = from * size, b = to * size
        var out = mutableBytes, i = 0
        while i + 32 <= whole {
            out.storeBytes(of: out.bytes.load(fromByteOffset: b + i, as: V.self).addingProduct(out.bytes.load(fromByteOffset: a + i, as: V.self), k), toByteOffset: b + i, as: V.self)
            i += 32
        }
        while i < whole { out.storeBytes(of: out.bytes.load(fromByteOffset: b + i, as: Element.self).addingProduct(out.bytes.load(fromByteOffset: a + i, as: Element.self), k), toByteOffset: b + i, as: Element.self); i += size }
    }
    /// The same with numbers from elsewhere.
    @inline(__always) mutating func add(_ k: Element, times from: Span<Element>, to: Int) {
        typealias V = Element.Vector
        let size = MemoryLayout<Element>.stride, whole = from.count * size, b = to * size, from = from.bytes
        var out = mutableBytes, i = 0
        while i + 32 <= whole { out.storeBytes(of: out.bytes.load(fromByteOffset: b + i, as: V.self).addingProduct(from.load(fromByteOffset: i, as: V.self), k), toByteOffset: b + i, as: V.self); i += 32 }
        while i < whole { out.storeBytes(of: out.bytes.load(fromByteOffset: b + i, as: Element.self).addingProduct(from.load(fromByteOffset: i, as: Element.self), k), toByteOffset: b + i, as: Element.self); i += size }
    }
    /// Turns two rows by an angle: each becomes `c` times itself, and `s` times the other, which is taken away from the first.
    @inline(__always) mutating func turn(_ first: Int, _ second: Int, _ count: Int, _ c: Element, _ s: Element) {
        typealias V = Element.Vector
        let size = MemoryLayout<Element>.stride, whole = count * size, a = first * size, b = second * size
        var out = mutableBytes, i = 0
        while i + 32 <= whole {
            let x = out.bytes.load(fromByteOffset: a + i, as: V.self), y = out.bytes.load(fromByteOffset: b + i, as: V.self)
            out.storeBytes(of: (x * c).addingProduct(y, -s), toByteOffset: a + i, as: V.self)
            out.storeBytes(of: (y * c).addingProduct(x, s), toByteOffset: b + i, as: V.self)
            i += 32
        }
        while i < whole {
            let x = out.bytes.load(fromByteOffset: a + i, as: Element.self), y = out.bytes.load(fromByteOffset: b + i, as: Element.self)
            out.storeBytes(of: (x * c).addingProduct(y, -s), toByteOffset: a + i, as: Element.self)
            out.storeBytes(of: (y * c).addingProduct(x, s), toByteOffset: b + i, as: Element.self)
            i += size
        }
    }
    @inline(__always) mutating func scale(_ range: Range<Int>, by k: Element) { for i in range { self[i] *= k } }
    @inline(__always) mutating func exchange(_ a: Int, _ b: Int, _ count: Int) { if a != b { for i in 0..<count { swapAt(a + i, b + i) } } }
    /// Adds multiples of two rows at once.
    @inline(__always) mutating func add(_ k: Element, times a: Span<Element>, _ l: Element, times b: Span<Element>, to: Int) {
        typealias V = Element.Vector
        precondition(a.count == b.count, "both are as long")
        let size = MemoryLayout<Element>.stride, whole = a.count * size, c = to * size, a = a.bytes, b = b.bytes
        var out = mutableBytes, i = 0
        while i + 32 <= whole { out.storeBytes(of: out.bytes.load(fromByteOffset: c + i, as: V.self).addingProduct(a.load(fromByteOffset: i, as: V.self), k).addingProduct(b.load(fromByteOffset: i, as: V.self), l), toByteOffset: c + i, as: V.self); i += 32 }
        while i < whole { out.storeBytes(of: out.bytes.load(fromByteOffset: c + i, as: Element.self).addingProduct(a.load(fromByteOffset: i, as: Element.self), k).addingProduct(b.load(fromByteOffset: i, as: Element.self), l), toByteOffset: c + i, as: Element.self); i += size }
    }
    /// Puts a matrix into a part of this one with its rows as columns: four rows and four columns at a time change places.
    @inline(__always) mutating func turn(_ from: Span<Element>, stride: Int, rows: Int, columns: Int, to: Int, stride wide: Int, times k: Element = 1) {
        let size = MemoryLayout<Element>.stride, from = from.bytes
        var out = mutableBytes, top = 0
        while top < rows {
            let high = Swift.min(16, rows - top)
            var c = 0
            while c < columns {
                var r = top
                if c + 4 <= columns {
                    while r + 4 <= top + high {
                        let all = fourByFour { from.load(fromByteOffset: ((r + $0) * stride + c) * size, as: Element.Four.self) }
                        for i in 0..<4 { out.storeBytes(of: all[i] * k, toByteOffset: (to + (c + i) * wide + r) * size, as: Element.Four.self) }
                        r += 4
                    }
                }
                while r < top + high { for i in 0..<Swift.min(4, columns - c) { out.storeBytes(of: from.load(fromByteOffset: (r * stride + c + i) * size, as: Element.self) * k, toByteOffset: (to + (c + i) * wide + r) * size, as: Element.self) }; r += 1 }
                c += 4
            }
            top += high
        }
    }
    /// Puts a matrix without gaps into a part of this one.
    /// - Parameter turned: Whether the rows of `from` are columns here.
    @inline(__always) mutating func put(_ from: Span<Element>, at: Int, rows: Int, columns: Int, stride: Int, turned: Bool = false) {
        typealias V = Element.Vector
        if turned { return turn(from, stride: rows, rows: columns, columns: rows, to: at, stride: stride) }
        let size = MemoryLayout<Element>.stride, from = from.bytes
        var out = mutableBytes
        for r in 0..<rows {
            let to = (at + r * stride) * size
            var c = 0
            while c + 32 / size <= columns { out.storeBytes(of: from.load(fromByteOffset: (r * columns + c) * size, as: V.self), toByteOffset: to + c * size, as: V.self); c += 32 / size }
            while c < columns { out.storeBytes(of: from.load(fromByteOffset: (r * columns + c) * size, as: Element.self), toByteOffset: to + c * size, as: Element.self); c += 1 }
        }
    }
    /// Adds the product of two matrices without gaps to a part of this one.
    mutating func add(product a: [Element], _ b: [Element], rows: Int, inner: Int, columns: Int, at: Int, stride: Int) {
        if rows == 0 || columns == 0 || inner == 0 { return }
        var part = _mutatingExtracting(droppingFirst: at)
        part.add(product: MatrixSpan(a.span, rows: rows, columns: inner), MatrixSpan(b.span, rows: inner, columns: columns), stride: stride)
    }
}
extension Span where Element: TiledElement {
    /// The sum of the products of two rows.
    @inline(__always) func product(_ first: Int, _ second: Int, _ count: Int) -> Element { product(first, of: extracting(second..<second + count)) }
    @inline(__always) func product(_ first: Int, of other: Span<Element>) -> Element {
        typealias V = Element.Vector
        let size = MemoryLayout<Element>.stride, whole = other.count * size, a = first * size, all = bytes, other = other.bytes
        var i = 0, s0 = V(), s1 = s0, s2 = s0, s3 = s0
        while i + 128 <= whole {
            s0 = s0.addingProduct(all.load(fromByteOffset: a + i, as: V.self), other.load(fromByteOffset: i, as: V.self))
            s1 = s1.addingProduct(all.load(fromByteOffset: a + i + 32, as: V.self), other.load(fromByteOffset: i + 32, as: V.self))
            s2 = s2.addingProduct(all.load(fromByteOffset: a + i + 64, as: V.self), other.load(fromByteOffset: i + 64, as: V.self))
            s3 = s3.addingProduct(all.load(fromByteOffset: a + i + 96, as: V.self), other.load(fromByteOffset: i + 96, as: V.self))
            i += 128
        }
        while i + 32 <= whole { s0 = s0.addingProduct(all.load(fromByteOffset: a + i, as: V.self), other.load(fromByteOffset: i, as: V.self)); i += 32 }
        var sum = ((s0 + s1) + (s2 + s3)).sum()
        while i < whole { sum = sum.addingProduct(all.load(fromByteOffset: a + i, as: Element.self), other.load(fromByteOffset: i, as: Element.self)); i += size }
        return sum
    }
    /// A part of a matrix without gaps, or its columns as rows.
    @inline(__always) func copied(at: Int = 0, rows: Int, columns: Int, stride: Int, turned: Bool = false, times k: Element = 1) -> [Element] {
        typealias V = Element.Vector
        var all = [Element](repeating: 0, count: rows * columns), span = all.mutableSpan
        if turned { span.turn(extracting(droppingFirst: Swift.min(at, count)), stride: stride, rows: rows, columns: columns, to: 0, stride: rows, times: k); return all }
        var out = span.mutableBytes
        let size = MemoryLayout<Element>.stride, wide = 32 / size
        for r in 0..<rows {
            let from = (at + r * stride) * size, to = r * columns * size
            var c = 0
            while c + wide <= columns { out.storeBytes(of: bytes.load(fromByteOffset: from + c * size, as: V.self) * k, toByteOffset: to + c * size, as: V.self); c += wide }
            while c < columns { out.storeBytes(of: bytes.load(fromByteOffset: from + c * size, as: Element.self) * k, toByteOffset: to + c * size, as: Element.self); c += 1 }
        }
        return all
    }
}
extension MatrixSpan where Element: TiledElement {
    /// All numbers without gaps, or its columns as rows.
    @inline(__always) func numbers(turned: Bool = false, times k: Element = 1) -> [Element] { numbers.copied(rows: rows, columns: columns, stride: stride, turned: turned, times: k) }
}

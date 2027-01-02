// MatrixKit/Rows.swift
// What everything here does with rows: numbers that follow each other, some vectors at a time.

import CMatrix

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
        let size = MemoryLayout<Element>.stride, whole = from.count * size, from = from.bytes
        // All rows are cut out first. Then they are as long as each other, and one look at the place is enough for all of them.
        var row = _mutatingExtracting(to..<to + whole / size), out = row.mutableBytes, i = 0
        while i + 32 <= whole { out.storeBytes(of: out.bytes.load(fromByteOffset: i, as: V.self).addingProduct(from.load(fromByteOffset: i, as: V.self), k), toByteOffset: i, as: V.self); i += 32 }
        while i < whole { out.storeBytes(of: out.bytes.load(fromByteOffset: i, as: Element.self).addingProduct(from.load(fromByteOffset: i, as: Element.self), k), toByteOffset: i, as: Element.self); i += size }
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
    @inline(__always) mutating func scale(_ range: Range<Int>, by k: Element) {
        typealias V = Element.Vector
        let size = MemoryLayout<Element>.stride, whole = range.count * size
        var row = _mutatingExtracting(range), out = row.mutableBytes, i = 0
        while i + 32 <= whole { out.storeBytes(of: out.bytes.load(fromByteOffset: i, as: V.self) * k, toByteOffset: i, as: V.self); i += 32 }
        while i < whole { out.storeBytes(of: out.bytes.load(fromByteOffset: i, as: Element.self) * k, toByteOffset: i, as: Element.self); i += size }
    }
    /// Puts a multiple of some numbers here.
    @inline(__always) mutating func put(_ k: Element, times from: Span<Element>, to: Int = 0) {
        typealias V = Element.Vector
        let size = MemoryLayout<Element>.stride, whole = from.count * size, from = from.bytes
        var row = _mutatingExtracting(to..<to + whole / size), out = row.mutableBytes, i = 0
        while i + 32 <= whole { out.storeBytes(of: from.load(fromByteOffset: i, as: V.self) * k, toByteOffset: i, as: V.self); i += 32 }
        while i < whole { out.storeBytes(of: from.load(fromByteOffset: i, as: Element.self) * k, toByteOffset: i, as: Element.self); i += size }
    }
    /// Two rows change places.
    @inline(__always) mutating func exchange(_ a: Int, _ b: Int, _ count: Int) {
        typealias V = Element.Vector
        let size = MemoryLayout<Element>.stride, whole = count * size, a = a * size, b = b * size
        var out = mutableBytes, i = 0
        while i + 64 <= whole {
            let x = out.bytes.load(fromByteOffset: a + i, as: V.self), y = out.bytes.load(fromByteOffset: a + i + 32, as: V.self)
            out.storeBytes(of: out.bytes.load(fromByteOffset: b + i, as: V.self), toByteOffset: a + i, as: V.self); out.storeBytes(of: out.bytes.load(fromByteOffset: b + i + 32, as: V.self), toByteOffset: a + i + 32, as: V.self)
            out.storeBytes(of: x, toByteOffset: b + i, as: V.self); out.storeBytes(of: y, toByteOffset: b + i + 32, as: V.self)
            i += 64
        }
        while i < whole {
            let x = out.bytes.load(fromByteOffset: a + i, as: Element.self)
            out.storeBytes(of: out.bytes.load(fromByteOffset: b + i, as: Element.self), toByteOffset: a + i, as: Element.self); out.storeBytes(of: x, toByteOffset: b + i, as: Element.self)
            i += size
        }
    }
    /// Puts a matrix into a part of this one with its rows as columns: four rows and four columns at a time change places.
    @inline(__always) mutating func turn(_ from: Span<Element>, stride: Int, rows: Int, columns: Int, to: Int, stride wide: Int) {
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
                        for i in 0..<4 { out.storeBytes(of: all[i], toByteOffset: (to + (c + i) * wide + r) * size, as: Element.Four.self) }
                        r += 4
                    }
                }
                while r < top + high { for i in 0..<Swift.min(4, columns - c) { out.storeBytes(of: from.load(fromByteOffset: (r * stride + c + i) * size, as: Element.self), toByteOffset: (to + (c + i) * wide + r) * size, as: Element.self) }; r += 1 }
                c += 4
            }
            top += high
        }
    }
}
extension Span where Element: TiledElement {
    /// The sum of the products of two rows.
    @inline(__always) func product(_ first: Int, _ second: Int, _ count: Int) -> Element { product(first, of: extracting(second..<second + count)) }
    @inline(__always) func product(_ first: Int, of other: Span<Element>) -> Element {
        typealias V = Element.Vector
        let size = MemoryLayout<Element>.stride, whole = other.count * size, all = extracting(first..<first + other.count).bytes, other = other.bytes
        var i = 0, s0 = V(), s1 = s0, s2 = s0, s3 = s0
        while i + 128 <= whole {
            s0 = s0.addingProduct(all.load(fromByteOffset: i, as: V.self), other.load(fromByteOffset: i, as: V.self))
            s1 = s1.addingProduct(all.load(fromByteOffset: i + 32, as: V.self), other.load(fromByteOffset: i + 32, as: V.self))
            s2 = s2.addingProduct(all.load(fromByteOffset: i + 64, as: V.self), other.load(fromByteOffset: i + 64, as: V.self))
            s3 = s3.addingProduct(all.load(fromByteOffset: i + 96, as: V.self), other.load(fromByteOffset: i + 96, as: V.self))
            i += 128
        }
        while i + 32 <= whole { s0 = s0.addingProduct(all.load(fromByteOffset: i, as: V.self), other.load(fromByteOffset: i, as: V.self)); i += 32 }
        var sum = ((s0 + s1) + (s2 + s3)).sum()
        while i < whole { sum = sum.addingProduct(all.load(fromByteOffset: i, as: Element.self), other.load(fromByteOffset: i, as: Element.self)); i += size }
        return sum
    }
    /// The numbers of a part without gaps.
    func copied(_ part: Part) -> [Element] {
        var all = [Element](repeating: 0, count: part.rows * part.columns), numbers = all.mutableSpan
        numbers.put(MatrixSpan(self, part), to: Part(rows: part.rows, columns: part.columns, stride: part.columns))
        return all
    }
}

extension MutableSpan where Element: TiledElement {
    /// Puts a matrix into a part of this one, with its rows as columns.
    mutating func turn(_ a: MatrixSpan<Element>, to part: Part) {
        precondition(part.rows == a.columns && part.columns == a.rows, "They fit each other")
        if part.isEmpty { return }
        if Element.bestEngine != .vectors && a.rows * a.columns >= Tile<Element>.manyTurned {
            var out = _mutatingExtracting(droppingFirst: part.at)
            if Element.unitTurn(a.numbers, &out, matrix_work(a.rows, a.columns, steps: 1, left: (a.stride, 0), right: (0, Tile<Element>.lanes), stride: part.stride)) { return }
        }
        turn(a.numbers, stride: a.stride, rows: a.rows, columns: a.columns, to: part.at, stride: part.stride)
    }
    /// The same for a part of this matrix. The two have nothing in common.
    mutating func turn(_ a: Part, to part: Part) {
        precondition(part.rows == a.columns && part.columns == a.rows, "They fit each other")
        if part.isEmpty { return }
        if Element.bestEngine != .vectors && a.rows * a.columns >= Tile<Element>.manyTurned
            && Element.unitTurn(within: &self, a.at, part.at, matrix_work(a.rows, a.columns, steps: 1, left: (a.stride, 0), right: (0, Tile<Element>.lanes), stride: part.stride)) { return }
        for top in Swift.stride(from: 0, to: a.rows, by: 16) { for c in 0..<a.columns { for r in top..<Swift.min(top + 16, a.rows) { self[part[c, r]] = self[a[r, c]] } } }
    }
    /// Puts a matrix into a part of this one as it is.
    mutating func put(_ a: MatrixSpan<Element>, to part: Part) {
        typealias V = Element.Vector
        precondition(part.rows == a.rows && part.columns == a.columns, "They fit each other")
        let size = MemoryLayout<Element>.stride, whole = a.columns * size, from = a.numbers.bytes
        var out = mutableBytes
        for r in 0..<a.rows {
            let x = r * a.stride * size, y = part[r, 0] * size
            var i = 0
            while i + 32 <= whole { out.storeBytes(of: from.load(fromByteOffset: x + i, as: V.self), toByteOffset: y + i, as: V.self); i += 32 }
            while i < whole { out.storeBytes(of: from.load(fromByteOffset: x + i, as: Element.self), toByteOffset: y + i, as: Element.self); i += size }
        }
    }
}
extension Span where Element: TiledElement {
    /// How far from zero the number is that is farthest from it. If one isn't a number, the result isn't one either.
    @inline(__always) func farthest(_ at: Int, _ count: Int) -> Element {
        typealias V = Element.Vector
        let size = MemoryLayout<Element>.stride, whole = count * size, all = extracting(at..<at + count).bytes
        var a = V(), b = a, c = a, d = a, i = 0
        while i + 128 <= whole {
            a = Element.farthest(a, all.load(fromByteOffset: i, as: V.self)); b = Element.farthest(b, all.load(fromByteOffset: i + 32, as: V.self))
            c = Element.farthest(c, all.load(fromByteOffset: i + 64, as: V.self)); d = Element.farthest(d, all.load(fromByteOffset: i + 96, as: V.self))
            i += 128
        }
        var most = Element.largest(Element.farthest(Element.farthest(a, b), Element.farthest(c, d)))
        while i < whole { let x = abs(all.load(fromByteOffset: i, as: Element.self)); if !(x <= most) && !most.isNaN { most = x }; i += size }
        return most
    }
    /// Where the number farthest from zero is, counted from `at` on.
    @inline(__always) func largest(_ at: Int, _ count: Int) -> Int {
        typealias V = Element.Vector
        let size = MemoryLayout<Element>.stride, some = 256 / size, all = extracting(at..<at + count).bytes
        var best: Element = -1, place = 0, k = 0
        // First in which group of numbers it is, and then where in there.
        while k + some <= count {
            let from = k * size
            var a = V(), b = a
            for i in 0..<4 { a = Element.farthest(a, all.load(fromByteOffset: from + i * 64, as: V.self)); b = Element.farthest(b, all.load(fromByteOffset: from + i * 64 + 32, as: V.self)) }
            let most = Element.largest(Element.farthest(a, b))
            if most > best { best = most; place = k }
            k += some
        }
        for i in k..<Swift.max(count, k) { let x = abs(self[at + i]); if x > best { best = x; place = i } }
        if place < k { for i in place..<place + some where abs(self[at + i]) == best { return i } }
        return place
    }
    /// The sum of the products of a row and of numbers that lie further apart.
    @inline(__always) func product(_ first: Int, everyFirst second: Int, _ stride: Int, _ count: Int) -> Element {
        var sum: Element = 0
        for i in 0..<count { sum.addProduct(self[first + i], self[second + i * stride]) }
        return sum
    }
}

// MARK: A matrix times a vector
// The matrix unit reads the second cache about four times as fast as one core does. So this is worth its while too, though it does next to nothing with each number.

extension MutableSpan where Element: TiledElement {
    /// Adds rows, each times one of the numbers, to what begins at a place here.
    mutating func add(_ numbers: Span<Element>, times a: MatrixSpan<Element>, to at: Int, _ way: Way = []) {
        typealias V = Element.Vector
        precondition(numbers.count == a.rows && at >= 0 && at + a.columns <= count, "They fit each other")
        if a.columns == 0 { return }
        if a.rows == 0 { if way.contains(.fresh) { for i in at..<at + a.columns { self[i] = 0 } }; return }
        if Element.bestEngine == .sme && a.rows * a.columns >= Tile<Element>.manyOnce {
            var out = _mutatingExtracting(at..<at + a.columns)
            if Element.unitSums(a.numbers, numbers, &out, matrix_work(a.rows, a.columns, steps: 1, left: (a.stride, 0), way)) { return }
        }
        addByCore(numbers, times: a, to: at, way)
    }
    /// The same without the matrix unit, which is better for some few rows that the core needs right afterwards. Four rows at once, so that the sums aren't read and written again for each.
    @inline(__always) mutating func addByCore(_ numbers: Span<Element>, times a: MatrixSpan<Element>, to at: Int = 0, _ way: Way = []) {
        typealias V = Element.Vector
        let size = MemoryLayout<Element>.stride, whole = a.columns * size, minus = way.contains(.minus)
        var row = _mutatingExtracting(at..<at + a.columns), out = row.mutableBytes, r = 0
        if way.contains(.fresh) { for i in 0..<a.columns { out.storeBytes(of: 0, toByteOffset: i * size, as: Element.self) } }
        while r < a.rows {
            let left = a.rows - r
            func number(_ i: Int) -> Element { i < left ? (minus ? -numbers[r + i] : numbers[r + i]) : 0 }
            let k0 = number(0), k1 = number(1), k2 = number(2), k3 = number(3)
            let r0 = a.row(r), r1 = a.row(r + Swift.min(1, left - 1)), r2 = a.row(r + Swift.min(2, left - 1)), r3 = a.row(r + Swift.min(3, left - 1))
            var i = 0
            while i + 32 <= whole {
                out.storeBytes(of: out.bytes.load(fromByteOffset: i, as: V.self).addingProduct(r0.load(fromByteOffset: i, as: V.self), k0).addingProduct(r1.load(fromByteOffset: i, as: V.self), k1)
                    .addingProduct(r2.load(fromByteOffset: i, as: V.self), k2).addingProduct(r3.load(fromByteOffset: i, as: V.self), k3), toByteOffset: i, as: V.self)
                i += 32
            }
            while i < whole {
                out.storeBytes(of: out.bytes.load(fromByteOffset: i, as: Element.self).addingProduct(r0.load(fromByteOffset: i, as: Element.self), k0).addingProduct(r1.load(fromByteOffset: i, as: Element.self), k1)
                    .addingProduct(r2.load(fromByteOffset: i, as: Element.self), k2).addingProduct(r3.load(fromByteOffset: i, as: Element.self), k3), toByteOffset: i, as: Element.self)
                i += size
            }
            r += 4
        }
    }
    /// Writes the sum of the products of each row and the numbers.
    /// - Parameter room: For four numbers for each row, and for 32 more.
    mutating func put(productsOf a: MatrixSpan<Element>, _ numbers: Span<Element>, at: Int, room: inout Room<Element>) {
        precondition(numbers.count == a.columns && at >= 0 && at + a.rows <= count, "They fit each other")
        if a.rows == 0 { return }
        if Element.bestEngine == .sme && a.rows * a.columns >= Tile<Element>.manyOnce {
            var isDone = false
            do { var out = room.mutableSpan; isDone = Element.unitDots(a.numbers, numbers, &out, matrix_work(a.rows, a.columns, steps: 1, left: (a.stride, 0))) }
            if isDone {
                // Four times 16 bytes belong together.
                let parts = room.span.bytes, size = MemoryLayout<Element>.stride, some = 16 / size
                for r in Swift.stride(from: 0, to: a.rows, by: some) {
                    let from = r * size * 4
                    for i in 0..<Swift.min(some, a.rows - r) {
                        let x = i * size
                        self[at + r + i] = (parts.load(fromByteOffset: from + x, as: Element.self) + parts.load(fromByteOffset: from + 16 + x, as: Element.self))
                            + (parts.load(fromByteOffset: from + 32 + x, as: Element.self) + parts.load(fromByteOffset: from + 48 + x, as: Element.self))
                    }
                }
                return
            }
        }
        putByCore(productsOf: a, numbers, at: at)
    }
    /// The same without the matrix unit: four rows at once, so that the numbers aren't read again for each.
    @inline(__always) mutating func putByCore(productsOf a: MatrixSpan<Element>, _ numbers: Span<Element>, at: Int = 0) {
        typealias V = Element.Vector
        precondition(numbers.count == a.columns && at >= 0 && at + a.rows <= count, "They fit each other")
        let size = MemoryLayout<Element>.stride, whole = a.columns * size, x = numbers.bytes
        var r = 0
        while r < a.rows {
            let last = a.rows - 1, r0 = a.row(r), r1 = a.row(Swift.min(r + 1, last)), r2 = a.row(Swift.min(r + 2, last)), r3 = a.row(Swift.min(r + 3, last))
            var a0 = V(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0, i = 0
            while i + 64 <= whole {
                let y = x.load(fromByteOffset: i, as: V.self), z = x.load(fromByteOffset: i + 32, as: V.self)
                a0.addProduct(r0.load(fromByteOffset: i, as: V.self), y); a1.addProduct(r1.load(fromByteOffset: i, as: V.self), y); a2.addProduct(r2.load(fromByteOffset: i, as: V.self), y); a3.addProduct(r3.load(fromByteOffset: i, as: V.self), y)
                b0.addProduct(r0.load(fromByteOffset: i + 32, as: V.self), z); b1.addProduct(r1.load(fromByteOffset: i + 32, as: V.self), z)
                b2.addProduct(r2.load(fromByteOffset: i + 32, as: V.self), z); b3.addProduct(r3.load(fromByteOffset: i + 32, as: V.self), z)
                i += 64
            }
            var sums = InlineArray<4, Element>(repeating: 0)
            sums[0] = (a0 + b0).sum(); sums[1] = (a1 + b1).sum(); sums[2] = (a2 + b2).sum(); sums[3] = (a3 + b3).sum()
            while i < whole {
                let y = x.load(fromByteOffset: i, as: Element.self)
                sums[0].addProduct(r0.load(fromByteOffset: i, as: Element.self), y); sums[1].addProduct(r1.load(fromByteOffset: i, as: Element.self), y)
                sums[2].addProduct(r2.load(fromByteOffset: i, as: Element.self), y); sums[3].addProduct(r3.load(fromByteOffset: i, as: Element.self), y)
                i += size
            }
            for i in 0..<Swift.min(4, a.rows - r) { self[at + r + i] = sums[i] }
            r += 4
        }
    }
}
extension MatrixSpan where Element: TiledElement {
    /// A part of numbers that are somewhere.
    @_lifetime(copy all)
    @inline(__always) init(_ all: Span<Element>, _ part: Part) {
        self.init(all.extracting(droppingFirst: Swift.min(part.at, all.count)), rows: part.rows, columns: part.columns, stride: part.stride)
    }
    /// The numbers of a row.
    @_lifetime(copy self)
    @inline(__always) func row(_ r: Int) -> RawSpan { numbers.extracting(r * stride..<r * stride + columns).bytes }
}

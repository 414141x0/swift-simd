// MatrixKit/Square.swift
// The smallest matrices, alone or as what larger ones are taken apart into. They fit into the first cache, and the core does them by itself.
//
// A sum takes four steps of time until the next number can be added to it, and a core can do four sums at once. So nothing here adds up one row for long: four rows are finished, and then all others get what these four do to them.

extension MutableSpan where Element: TiledElement {
    /// How many numbers a vector has.
    @inline(__always) private static var lanes: Int { 32 / MemoryLayout<Element>.stride }

    /// Finds the triangle that gives a matrix if it is multiplied by itself turned. It is above the diagonal, and what is below it is of no use afterwards. The matrix is all that is here, has up to 32 rows, and they have place for
    /// whole vectors.
    /// - Returns: Whether there is one.
    mutating func root(_ n: Int, stride wide: Int) -> Bool {
        let size = MemoryLayout<Element>.stride
        var numbers = InlineArray<32, Element.Four>(repeating: Element.Four(repeating: 0))
        for top in Swift.stride(from: 0, to: n, by: 4) {
            let end = Swift.min(top + 4, n)
            for k in top..<end {
                var left = self[k * wide + k]
                for i in top..<k { left.addProduct(-self[i * wide + k], self[i * wide + k]) }
                if !(left > 0) || !left.isFinite { return false }
                finish(k, by: top..<k, times: InlineArray<4, Element> { top + $0 < k ? self[(top + $0) * wide + k] : 0 }, 1 / left.squareRoot(), top..<n, wide)
            }
            if end == n { break }
            // What each of the rows below is made of: a column of these four.
            do {
                let all = bytes
                for x in Swift.stride(from: end, to: n, by: 4) {
                    let four = fourByFour { all.load(fromByteOffset: ((top + $0) * wide + x) * size, as: Element.Four.self) }
                    for i in 0..<4 { numbers[x + i] = -four[i] }
                }
            }
            take(top, from: end..<n, end..<n, wide, isUpper: true) { numbers[$0] }
        }
        return true
    }
    /// Writes what undoes a triangle. Its other half isn't looked at. What is here are zeros, with 32 numbers from row to row.
    mutating func undo(_ t: MatrixSpan<Element>, isUpper: Bool, hasOnes: Bool) {
        // Each row begins as one of a matrix that changes nothing, and loses what the ones before have of it. So a triangle comes out again.
        for r in 0..<t.rows { self[r * 33] = 1 }
        let size = MemoryLayout<Element>.stride, all = t.numbers.bytes, wide = t.stride * size
        solve(t.rows, goesDown: !isUpper, { isUpper ? $0.lowerBound..<t.rows : 0..<$0.upperBound }, scale: { hasOnes ? 1 : 1 / t[$0, $0] }, share: { t[$0, $1] }) { all.load(fromByteOffset: $0 * wide + $1 * size, as: Element.Four.self) }
    }
    /// Solves for up to 32 columns, which are here with 32 numbers from row to row.
    /// - Parameter t: The triangle, turned.
    mutating func solve(turned t: MatrixSpan<Element>, goesDown: Bool, hasOnes: Bool, columns: Int) {
        solve(t.rows, goesDown: goesDown, { _ in 0..<columns }, scale: { hasOnes ? 1 : 1 / t[$0, $0] }, share: { t[$1, $0] }) { Element.Four(t[$1, $0], t[$1 + 1, $0], t[$1 + 2, $0], t[$1 + 3, $0]) }
    }
    /// - Parameters:
    ///   - columns: Where some rows have numbers.
    ///   - scale: What a row is multiplied by when everything was taken away from it.
    ///   - share: How much of another row has to be taken away from a row, and the same for four rows that follow each other.
    @inline(__always) private mutating func solve(_ n: Int, goesDown: Bool, _ columns: (Range<Int>) -> Range<Int>, scale: (Int) -> Element, share: (_ row: Int, _ other: Int) -> Element, four: (_ row: Int, _ first: Int) -> Element.Four) {
        for i in Swift.stride(from: 0, to: n, by: 4) {
            let top = goesDown ? i : (n - 1) / 4 * 4 - i, end = Swift.min(top + 4, n), columns = columns(top..<end)
            for j in 0..<end - top {
                let r = goesDown ? top + j : end - 1 - j, known = goesDown ? top..<r : r + 1..<end
                finish(r, by: known, times: InlineArray<4, Element> { $0 < known.count ? share(r, known.lowerBound + $0) : 0 }, scale(r), columns, 32)
            }
            let others = goesDown ? end..<n : 0..<top
            if end - top == 4 { take(top, from: others, columns, 32) { -four($0, top) } } else {
                take(top, from: others, columns, 32) { r in Element.Four(-share(r, top), end - top > 1 ? -share(r, top + 1) : 0, end - top > 2 ? -share(r, top + 2) : 0, 0) }
            }
        }
    }
    /// Takes multiples of up to three rows before it away from a row, and scales it.
    @inline(__always) private mutating func finish(_ row: Int, by rows: Range<Int>, times numbers: InlineArray<4, Element>, _ scale: Element, _ columns: Range<Int>, _ wide: Int) {
        var bytes = mutableBytes, all = MutableSpan<Element.Vector>(mutating: &bytes)
        let lanes = Self.lanes, wide = wide / lanes
        for x in columns.lowerBound / lanes..<(columns.upperBound + lanes - 1) / lanes {
            var a = all[row * wide + x]
            for i in 0..<rows.count { a.addProduct(all[(rows.lowerBound + i) * wide + x], -numbers[i]) }
            all[row * wide + x] = a * scale
        }
    }
    /// Adds four rows, each times a number, to all rows of a part. Four of them at once, so that what is added stays in the core while it is needed.
    /// - Parameters:
    ///   - columns: Of these, all vectors that have one of them.
    ///   - wide: How many numbers there are from row to row, which have to be whole vectors.
    ///   - isUpper: Whether what is below the diagonal doesn't matter.
    @inline(__always) private mutating func take(_ top: Int, from rows: Range<Int>, _ columns: Range<Int>, _ wide: Int, isUpper: Bool = false, _ numbers: (Int) -> Element.Four) {
        typealias V = Element.Vector
        // As vectors, each place needs only one comparison.
        var bytes = mutableBytes, all = MutableSpan<V>(mutating: &bytes)
        let lanes = Self.lanes, wide = wide / lanes, end = (columns.upperBound + lanes - 1) / lanes
        @inline(__always) func add(_ i: Int, _ all: inout MutableSpan<V>, _ a: V, _ b: V, _ c: V, _ d: V, _ k: Element.Four) { all[i] = all[i].addingProduct(a, k.x).addingProduct(b, k.y).addingProduct(c, k.z).addingProduct(d, k.w) }
        var r = rows.lowerBound
        while r < rows.upperBound {
            let isFour = r + 4 <= rows.upperBound, k = numbers(r), l = isFour ? numbers(r + 1) : k, m = isFour ? numbers(r + 2) : k, n = isFour ? numbers(r + 3) : k
            var x = (isUpper ? Swift.max(r, columns.lowerBound) : columns.lowerBound) / lanes, from = top * wide + x, to = r * wide + x
            while x < end {
                let a = all[from], b = all[from &+ wide], c = all[from &+ 2 &* wide], d = all[from &+ 3 &* wide]
                add(to, &all, a, b, c, d, k)
                if isFour { add(to &+ wide, &all, a, b, c, d, l); add(to &+ 2 &* wide, &all, a, b, c, d, m); add(to &+ 3 &* wide, &all, a, b, c, d, n) }
                x &+= 1; from &+= 1; to &+= 1
            }
            r += isFour ? 4 : 1
        }
    }
    /// Adds multiples of the rows above to each of four rows, in some columns.
    @inline(__always) private mutating func finishFour(_ top: Int, _ columns: Range<Int>, _ wide: Int, _ second: Element.Four, _ third: Element.Four, _ fourth: Element.Four) {
        typealias V = Element.Vector
        var bytes = mutableBytes, all = MutableSpan<V>(mutating: &bytes)
        let lanes = Self.lanes, wide = wide / lanes, at = top * wide
        for x in columns.lowerBound / lanes..<(columns.upperBound + lanes - 1) / lanes {
            let i = at &+ x, a = all[i], b = all[i &+ wide].addingProduct(a, second.x)
            let c = all[i &+ 2 &* wide].addingProduct(a, third.x).addingProduct(b, third.y), d = all[i &+ 3 &* wide].addingProduct(a, fourth.x).addingProduct(b, fourth.y).addingProduct(c, fourth.z)
            all[i &+ wide] = b; all[i &+ 2 &* wide] = c; all[i &+ 3 &* wide] = d
        }
    }

    // MARK: Equations

    /// Solves for one column of up to 32 numbers.
    /// - Parameter t: The triangle, turned. So what one number does to all others lies in a row.
    @inline(__always) mutating func solveOne(turned t: MatrixSpan<Element>, goesDown: Bool, hasOnes: Bool) {
        let n = t.rows
        for i in 0..<n {
            let r = goesDown ? i : n - 1 - i, x = hasOnes ? self[r] : self[r] / t[r, r], rest = goesDown ? r + 1..<n : 0..<r
            self[r] = x
            add(-x, times: t.numbers.extracting(r * t.stride + rest.lowerBound..<r * t.stride + rest.upperBound), to: rest.lowerBound)
        }
    }

    /// Takes some columns of a matrix apart that has up to 128 rows. Below the diagonal is how much of each row was taken away from the ones after it, and on it and above is what was left. The matrix is all that is here, and its
    /// rows have place for whole vectors.
    /// - Parameters:
    ///   - done: Which columns: all, or a number of them that four divides. Rows that come after as many don't know yet what that does to the columns after these.
    ///   - moves: Gets for each row which one it changed places with.
    /// - Returns: Whether there was something to divide by in each.
    mutating func eliminate(_ done: Range<Int>, of n: Int, stride wide: Int, _ moves: inout InlineArray<128, Int>) -> Bool {
        typealias Four = Element.Four
        let size = MemoryLayout<Element>.stride
        var isWhole = true, numbers = InlineArray<128, Four>(repeating: Four(repeating: 0))
        for top in Swift.stride(from: done.lowerBound, to: done.upperBound, by: 4) {
            // Four columns are read once, and written once when they are done.
            let end = Swift.min(top + 4, n), some = end - top
            if some == 4 { let all = bytes; for r in top..<n { numbers[r] = all.load(fromByteOffset: (r * wide + top) * size, as: Four.self) } } else { for r in top..<n { for j in 0..<some { numbers[r][j] = self[r * wide + top + j] } } }
            do {
                var all = numbers.mutableSpan, rows = all._mutatingExtracting(top..<n), most = Four(repeating: 0)
                for r in rows.indices { most = Element.farthest(most, rows[r]) }
                @inline(__always) func finish<let j: Int>(_ column: Column<j>, _ rows: inout MutableSpan<Four>, _ most: inout Four, _ all: inout MutableSpan<Element>, _ moves: inout InlineArray<128, Int>) {
                    if j >= some { return }
                    let (best, isGood) = Self.eliminate(column, &rows, &most)
                    if !isGood { isWhole = false }
                    moves[top + j] = top + best
                    if best != j { all.exchange((top + j) * wide, (top + best) * wide, n) }
                }
                finish(Column<0>(), &rows, &most, &self, &moves); finish(Column<1>(), &rows, &most, &self, &moves)
                finish(Column<2>(), &rows, &most, &self, &moves); finish(Column<3>(), &rows, &most, &self, &moves)
            }
            if some < 4 { for r in top..<n { for j in 0..<some { self[r * wide + top + j] = numbers[r][j] } }; break }
            // These four rows first, as each needs the ones above, and then all others at once. That may also change what is before the first column, as long as the columns that are done aren't written yet.
            for r in top..<n { numbers[r] = -numbers[r] }
            finishFour(top, end..<done.upperBound, wide, numbers[top + 1], numbers[top + 2], numbers[top + 3])
            take(top, from: end..<n, end..<done.upperBound, wide) { numbers[$0] }
            var out = mutableBytes
            for r in top..<n { out.storeBytes(of: -numbers[r], toByteOffset: (r * wide + top) * size, as: Four.self) }
        }
        // The columns after these wait until no row of these changes places any more.
        if done.upperBound < n {
            for top in Swift.stride(from: done.lowerBound, to: done.upperBound, by: 4) {
                do { let all = bytes; for r in top..<done.upperBound { numbers[r] = -all.load(fromByteOffset: (r * wide + top) * size, as: Four.self) } }
                finishFour(top, done.upperBound..<n, wide, numbers[top + 1], numbers[top + 2], numbers[top + 3])
                take(top, from: top + 4..<done.upperBound, done.upperBound..<n, wide) { numbers[$0] }
            }
        }
        return isWhole
    }
    /// One column: the row with the largest number in it changes places with its first one, and then each row after that gets to know its share of it.
    /// - Parameter most: The largest numbers of all columns. Gets those of what is left, which are found on the way.
    /// - Returns: Which row was the first one, and whether there was something to divide by.
    @inline(__always) private static func eliminate<let j: Int>(_ column: Column<j>, _ rows: inout MutableSpan<Element.Four>, _ most: inout Element.Four) -> (best: Int, isGood: Bool) {
        let largest = most[j]
        var best = j
        while best < rows.count, abs(rows[best][j]) != largest { best += 1 }
        // One of them isn't a number.
        if best == rows.count { return (j, false) }
        if best != j { rows.swapAt(j, best) }
        let first = rows[j], own = first[j]
        var rest = -first, next = Element.Four(repeating: 0)
        for i in 0...j { rest[i] = 0 }
        @inline(__always) func each(_ share: (Element) -> Element) {
            for r in j + 1..<Swift.max(rows.count, j + 1) {
                var row = rows[r]
                let share = share(row[j])
                row.addProduct(rest, share); row[j] = share
                next = Element.farthest(next, row)
                rows[r] = row
            }
        }
        // One divided by a very small number would be too large.
        if abs(own) > .leastNormalMagnitude * 4 { let scale = 1 / own; each { $0 * scale } } else if own != 0 { each { $0 / own } } else { each { _ in 0 } }
        most = next
        return (best, own != 0 && own.isFinite)
    }
}
/// One of four columns. Which one it is is known when this is compiled, so that a number needn't leave its vector.
private struct Column<let j: Int> {}

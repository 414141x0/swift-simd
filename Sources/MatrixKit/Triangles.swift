// MatrixKit/Triangles.swift
// Two triangles in one square: what remains of a matrix that was taken apart to solve equations.

/// A matrix as a product of two triangles, laid out for solving.
///
/// Solving with a triangle goes row by row: what is known already is taken away from the rest, and that is a product. The product is quickest if what it multiplies by is there turned. So above the diagonal is, turned, the
/// triangle that is solved from the top down, and below it, turned as well, the one that is solved from the bottom up.
///
/// The small squares on the diagonal are there a second time, as what undoes them. Multiplying by that is many times as fast as solving, and everybody who solves needs the same ones.
struct Triangles<Element: MatrixElement>: Sendable {
    /// How many rows are in use.
    var size: Int
    var all: Room<Element>
    /// What undoes the squares on the diagonal, turned: for the way down and for the way up.
    var down: Room<Element>, up: Room<Element>

    /// Whether the one for the way down has ones on its diagonal, which aren't written anywhere.
    let hasOnes: Bool

    /// The rows of a square. If there aren't more, solving is quicker than finding what undoes it first.
    static var side: Int { 32 }

    init(size: Int, hasOnes: Bool) {
        self.size = size; self.hasOnes = hasOnes
        all = Room(size * Room<Element>.stride(size))
        down = Room(size > Self.side ? (size + Self.side - 1) / Self.side * Self.side * Self.side : 0)
        up = down
    }
    var whole: Part { Part(rows: size, columns: size, stride: Room<Element>.stride(size)) }
    /// Where the square that begins at a row is, among those that undo.
    static func square(_ rows: Range<Int>) -> Part { Part(at: rows.lowerBound * side, rows: rows.count, columns: rows.count, stride: side) }
    /// About half of some rows, as a number of whole squares.
    static func half(_ count: Int) -> Int { (count / 2 + side - 1) / side * side }

    func diagonal(_ i: Int) -> Element { all.span[whole[i, i]] }
}

extension Triangles where Element: TiledElement {
    /// Puts the solution into the place of some rows: first with the one triangle, and then with the other.
    func solve(_ b: inout MutableSpan<Element>, _ x: Part) {
        if size <= Self.side { return solveSmall(&b, x) }
        solve(0..<size, &b, x, goesDown: true); solve(0..<size, &b, x, goesDown: false)
    }
    /// Some columns at a time, in a place of their own.
    private func solveSmall(_ b: inout MutableSpan<Element>, _ x: Part) {
        let t = MatrixSpan(all.span, whole)
        if x.columns < 8 {
            for c in 0..<x.columns {
                var column = InlineArray<32, Element> { $0 < size ? b[x[$0, c]] : 0 }, numbers = column.mutableSpan
                numbers.solveOne(turned: t, goesDown: true, hasOnes: hasOnes); numbers.solveOne(turned: t, goesDown: false, hasOnes: false)
                for r in 0..<size { b[x[r, c]] = numbers[r] }
            }
            return
        }
        var square = Square<Element>(), numbers = square.numbers
        for from in Swift.stride(from: 0, to: x.columns, by: Self.side) {
            let here = x[0..<size, from..<min(from + Self.side, x.columns)], there = Part(rows: size, columns: here.columns, stride: Self.side)
            numbers.put(MatrixSpan(b.span, here), to: there)
            numbers.solve(turned: t, goesDown: true, hasOnes: hasOnes, columns: here.columns); numbers.solve(turned: t, goesDown: false, hasOnes: false, columns: here.columns)
            b.put(MatrixSpan(numbers.span, there), to: here)
        }
    }

    /// With only one of them.
    func solve(_ b: inout MutableSpan<Element>, _ x: Part, goesDown: Bool) { solve(0..<size, &b, x, goesDown: goesDown) }

    private func solve(_ rows: Range<Int>, _ b: inout MutableSpan<Element>, _ x: Part, goesDown: Bool) {
        let columns = 0..<x.columns
        if rows.count <= Self.side { return b.multiply(x[rows, columns], by: MatrixSpan((goesDown ? down : up).span, Self.square(rows)), goesDown: goesDown) }
        let middle = rows.lowerBound + Self.half(rows.count), upper = rows.lowerBound..<middle, lower = middle..<rows.upperBound
        let (first, second) = goesDown ? (upper, lower) : (lower, upper), between = MatrixSpan(all.span, whole[first, second])
        solve(first, &b, x, goesDown: goesDown)
        if x.columns == 1 && x.stride == 1 {
            let known = b.span.copied(x[first, columns])
            b.add(known.span, times: between, to: x[second.lowerBound, 0], .minus)
        } else { b.add(turned: between, x[first, columns], to: x[second, columns], .minus) }
        solve(second, &b, x, goesDown: goesDown)
    }

    // MARK: A symmetric matrix

    /// Finds the triangle that gives the matrix if it is multiplied by itself turned. Only what is on the diagonal of the matrix and below it is looked at.
    /// - Returns: Whether there is one.
    mutating func takeRoot(_ a: MatrixSpan<Element>) -> Bool {
        let whole = whole
        var room = all.taken(), undone = down.taken()
        defer { all = room; down = undone }
        do {
            var numbers = room.mutableSpan, squares = undone.mutableSpan
            if size <= Self.side {
                // So few rows the core turns too, so that it needn't wait for the matrix unit to hand over what it wrote.
                numbers.turn(a.numbers, stride: a.stride, rows: size, columns: size, to: 0, stride: whole.stride)
                guard numbers.root(size, stride: whole.stride) else { return false }
            } else {
                numbers.turn(a, to: whole)
                guard Self.root(&numbers, &squares, whole, 0..<size) else { return false }
            }
            numbers.mirror(whole)
        }
        if size > Self.side { turnSquares(undone.span) }
        return true
    }
    /// If one triangle is the other one turned, so is what undoes it.
    mutating func turnSquares(_ down: Span<Element>) {
        let rows = size
        var turned = up.mutableSpan
        for i in Swift.stride(from: 0, to: rows, by: Self.side) { let square = Self.square(i..<min(i + Self.side, rows)); turned.turn(MatrixSpan(down, square), to: square) }
    }
    /// The triangle is made above the diagonal, as rows that follow each other are what the product takes. Below it nothing is looked at.
    static func root(_ all: inout MutableSpan<Element>, _ undone: inout MutableSpan<Element>, _ whole: Part, _ part: Range<Int>) -> Bool {
        if part.count > side {
            let middle = part.lowerBound + half(part.count), first = part.lowerBound..<middle, second = middle..<part.upperBound, right = whole[first, second]
            guard root(&all, &undone, whole, first) else { return false }
            all.solve(whole, first, right, undone.span)
            all.add(turned: right, right, to: whole[both: second], [.minus, .upper])
            return root(&all, &undone, whole, second)
        }
        // In a place of its own, so that the core waits only once for what the matrix unit does to its neighbours.
        var square = Square<Element>(), numbers = square.numbers
        let here = whole[both: part], there = Part(rows: part.count, columns: part.count, stride: side)
        numbers.put(MatrixSpan(all.span, here), to: there)
        guard numbers.root(part.count, stride: side) else { return false }
        all.put(MatrixSpan(numbers.span, there), to: here)
        undone.undo(MatrixSpan(numbers.span, there), Self.square(part), isUpper: true, hasOnes: false)
        return true
    }
}

extension MutableSpan where Element: TiledElement {
    /// Solves for some rows that are in the same matrix as the triangle, which is above the diagonal, from the top down.
    mutating func solve(_ whole: Part, _ rows: Range<Int>, _ x: Part, _ undone: Span<Element>) {
        typealias T = Triangles<Element>
        if x.isEmpty { return }
        let columns = 0..<x.columns
        if rows.count <= T.side { return multiply(x, by: MatrixSpan(undone, T.square(rows)), goesDown: true) }
        let half = T.half(rows.count), middle = rows.lowerBound + half
        solve(whole, rows.lowerBound..<middle, x[0..<half, columns], undone)
        add(turned: whole[rows.lowerBound..<middle, middle..<rows.upperBound], x[0..<half, columns], to: x[half..<x.rows, columns], .minus)
        solve(whole, middle..<rows.upperBound, x[half..<x.rows, columns], undone)
    }
    /// The same for a triangle from elsewhere.
    /// - Parameters:
    ///   - isTurned: Whether it is there turned.
    ///   - goesDown: Whether the first row is known first, and not the last one.
    ///   - undone: What undoes its small squares, turned if the triangle isn't.
    mutating func solve(_ triangle: MatrixSpan<Element>, _ rows: Range<Int>, _ x: Part, _ undone: Span<Element>, isTurned: Bool = true, goesDown: Bool = true) {
        typealias T = Triangles<Element>
        let columns = 0..<x.columns
        if rows.count <= T.side { return multiply(x, by: MatrixSpan(undone, T.square(rows)), goesDown: goesDown) }
        let half = T.half(rows.count), middle = rows.lowerBound + half, upper = (rows.lowerBound..<middle, x[0..<half, columns]), lower = (middle..<rows.upperBound, x[half..<x.rows, columns])
        let (first, second) = goesDown ? (upper, lower) : (lower, upper)
        solve(triangle, first.0, first.1, undone, isTurned: isTurned, goesDown: goesDown)
        if isTurned { add(turned: triangle[first.0, second.0], first.1, to: second.1, .minus) } else {
            let known = span.copied(first.1)
            var rest = _mutatingExtracting(droppingFirst: second.1.at)
            rest.add(triangle[second.0, first.0], MatrixSpan(known.span, rows: first.1.rows, columns: x.columns), stride: x.stride, .minus)
        }
        solve(triangle, second.0, second.1, undone, isTurned: isTurned, goesDown: goesDown)
    }
    /// Multiplies a small triangle, turned, by some rows, and puts the product into their place.
    ///
    /// Each row becomes a sum of itself and of those before it. Whoever needs most of them goes first, and so each finds the others as they were.
    mutating func multiply(_ x: Part, by triangle: MatrixSpan<Element>, goesDown: Bool) {
        let n = x.rows, some = Tile<Element>.lanes
        // The matrix unit takes longer to begin than a few columns take altogether.
        if x.columns < 8 {
            for c in 0..<x.columns {
                let old = InlineArray<32, Element> { $0 < n ? self[x[$0, c]] : 0 }
                var new = InlineArray<32, Element>(repeating: 0)
                do { var sums = new.mutableSpan; sums.add(old.span.extracting(first: n), times: triangle, to: 0) }
                for r in 0..<n { self[x[r, c]] = new[r] }
            }
            return
        }
        for i in Swift.stride(from: 0, to: n, by: some) {
            let top = goesDown ? (n - 1) / some * some - i : i, rows = top..<Swift.min(top + some, n), needed = goesDown ? 0..<rows.upperBound : rows.lowerBound..<n
            add(turned: triangle[needed, rows], x[needed, 0..<x.columns], to: x[rows, 0..<x.columns], .fresh)
        }
    }
    /// Writes what undoes a small triangle to a place where its square belongs.
    mutating func undo(_ triangle: MatrixSpan<Element>, _ place: Part, isUpper: Bool, hasOnes: Bool) {
        var square = _mutatingExtracting(place.at..<place.at + 1024)
        for i in 0..<1024 { square[i] = 0 }
        square.undo(triangle, isUpper: isUpper, hasOnes: hasOnes)
    }
    /// Puts what is above the diagonal below it too.
    mutating func mirror(_ part: Part) {
        let n = part.rows, size = MemoryLayout<Element>.stride
        if n <= 16 {
            // Four rows and four columns at a time change places, and what is left of them one by one.
            var out = mutableBytes
            for r in Swift.stride(from: 0, to: n / 4 * 4, by: 4) { for c in Swift.stride(from: 0, through: r, by: 4) {
                let all = fourByFour { out.bytes.load(fromByteOffset: part[c + $0, r] * size, as: Element.Four.self) }
                if c < r { for i in 0..<4 { out.storeBytes(of: all[i], toByteOffset: part[r + i, c] * size, as: Element.Four.self) } } else { for i in 1..<4 { for j in 0..<i { out.storeBytes(of: all[i][j], toByteOffset: part[r + i, c + j] * size, as: Element.self) } } }
            } }
            for r in n / 4 * 4..<n { for c in 0..<r { self[part[r, c]] = self[part[c, r]] } }
            return
        }
        let half = (n / 2 + 15) / 16 * 16
        mirror(part[both: 0..<half])
        turn(part[0..<half, half..<n], to: part[half..<n, 0..<half])
        mirror(part[both: half..<n])
    }
    /// Makes rows of the columns of a square, in its own place.
    mutating func turnOver(_ part: Part) {
        let n = part.rows, some = Tile<Element>.lanes
        var done = Element.bestEngine == .sme ? n / some * some : 0
        if done > 0 && !Element.unitTurnOver(&self, part.at, done, part.stride) { done = 0 }
        for r in done..<n { for c in 0..<r { swapAt(part[r, c], part[c, r]) } }
    }
    /// Rows change places, two and two.
    /// - Parameter places: Where each of both begins.
    mutating func exchange(_ places: Span<Int>, _ count: Int) {
        if places.isEmpty || count == 0 { return }
        if Element.bestEngine == .sme && places.count * count >= Tile<Element>.manyOnce && Element.unitExchange(&self, places, count) { return }
        for i in Swift.stride(from: 0, to: places.count, by: 2) { exchange(places[i], places[i + 1], count) }
    }
}

/// Room for a small square, which the compiler keeps on the stack.
struct Square<Element: TiledElement>: ~Copyable {
    /// A struct begins where its strictest member may, so what comes after this begins where a vector may too.
    private var start = Element.Vector(repeating: 0)
    private var all = InlineArray<1024, Element>(repeating: 0)
    /// Thirty-two rows of as many numbers.
    var numbers: MutableSpan<Element> { @_lifetime(&self) mutating get { all.mutableSpan } }
}

// MatrixKit/Steps.swift
// Matrices that are too large for one core: some rows are taken apart, and everybody else can change the other rows by them.
//
// Both ways go from the top down, some rows at a time, in the place where the matrix is. What a step does to a row below follows from that row and the ones of the step alone. So the others can be given to cores or to a
// GPU as one likes, all at once. And whoever takes the next rows first, and takes them apart while the others are still busy, never lets anybody wait.

/// One step of ``LU`` for a large matrix: some columns are taken apart, and then all others can be changed by them.
///
/// Columns are given as rows here, so that what belongs together lies together. Whoever has the whole matrix turned takes its first rows apart, changes all others on as many cores as there are, and goes on with what is left:
///
///     var step = LUStep<Float>(columns: 128)
///     step.takeApart(&next)                                           // 128 columns as rows, from the diagonal on
///     let done = next.span
///     others.concurrentForEach(partsOf: 64 * n) { _, part in          // all others, as rows of n numbers too
///         var some = MutableMatrixSpan(&part, rows: part.count / n, columns: n)
///         step.update(&some, by: done)
///     }
///
/// Nobody has to wait for all of them: as soon as the next 128 are changed, they can be taken apart while others are still at work.
///
/// What comes out is, turned back, the same as with ``LU``: one triangle below the diagonal with ones on it, and the other one on the diagonal and above it. Their product is the matrix with its rows in another order.
public struct LUStep<Element: MatrixElement>: Sendable {
    /// How many columns were taken apart.
    public private(set) var count = 0
    /// Whether there was a column without anything to divide by.
    public fileprivate(set) var isSingular = false
    fileprivate var order: [Int]
    /// What undoes the small squares on the diagonal, for both ways.
    fileprivate var down: Room<Element>, up: Room<Element>, work: Room<Element>

    /// - Parameter columns: How many columns there are in a step at most. What is there for them is used again by the next ones.
    public init(columns: Int) {
        precondition(columns > 0, "A step has columns")
        let all = Triangles<Element>.room(columns)
        order = Array(0..<columns); down = Room(all); up = Room(all); work = Room(0)
    }
    /// Takes the next columns apart, where they are.
    /// - Parameter columns: As rows, from the diagonal on.
    public mutating func takeApart(_ columns: inout MutableMatrixSpan<Element>) {
        precondition(columns.rows <= order.count && columns.rows <= columns.columns, "A step has fewer columns, and there are rows for all of them")
        count = columns.rows; isSingular = false
        if count > 0 { Element._takeApart(&columns, into: &self) }
    }
    /// Which rows of the matrix change places: first the one on the diagonal and the one that is said first, then the next one and the second, and so on. The columns of the step know it already, and those that are updated learn it.
    public var moves: ArraySlice<Int> { order[..<count] }
    /// What the upper rows of all other columns are multiplied by from the left, after they have changed places. Then the product of what is below in the columns of the step and of these rows is taken away from the rest:
    ///
    ///     upper = undo · upper,  rest -= (columns of the step) · upper
    ///
    /// That is all that ``update(_:by:)`` does, for those who do it in another way.
    /// - Parameter columns: Those of the step, as rows.
    public func undo(_ columns: MatrixSpan<Element>) -> [Element] {
        var all = [Element](repeating: 0, count: count * count)
        for i in 0..<count { all[i * count + i] = 1 }
        var x = MutableMatrixSpan(all.mutableSpan, rows: count, columns: count)
        if count > 0 { Element._solve(&x, columns[0..<count, 0..<count], down.span, isTurned: true, goesDown: true) }
        return all
    }
    /// What the step does to other columns. It doesn't matter which ones and how many, and several tasks can do it at the same time.
    /// - Parameters:
    ///   - others: As rows too, from the same row of the matrix on.
    ///   - columns: Those of the step, as rows.
    public func update(_ others: inout MutableMatrixSpan<Element>, by columns: MatrixSpan<Element>) {
        precondition(columns.rows == count && others.columns == columns.columns, "These aren't the columns of the step")
        if others.rows > 0 && count > 0 { Element._update(&others, by: columns, self) }
    }
    /// Solves for the rows of the step: on the way down by what is below the diagonal, and on the way up by what is on it and above.
    /// - Parameter square: The rows and columns of the step, as they are in the matrix.
    public func solve(_ b: inout MutableMatrixSpan<Element>, by square: MatrixSpan<Element>, goesDown: Bool) {
        precondition(b.rows == count && square.rows == count && square.columns == count, "There is a row for each column of the step")
        if b.rows > 0 && b.columns > 0 { Element._solve(&b, square, (goesDown ? down : up).span, isTurned: false, goesDown: goesDown) }
    }
}

/// One step of ``Cholesky`` for a large matrix. It is used like ``LUStep``, and only what is on the diagonal of the matrix and above it is ever looked at.
public struct CholeskyStep<Element: MatrixElement>: Sendable {
    /// How many rows were taken apart.
    public private(set) var count = 0
    fileprivate let most: Int
    fileprivate var down: Room<Element>, up: Room<Element>

    /// - Parameter rows: How many rows there are in a step at most.
    public init(rows: Int) {
        precondition(rows > 0, "A step has rows")
        most = rows; down = Room(Triangles<Element>.room(rows)); up = down
    }
    /// Takes the next rows apart, where they are. Their first column is that of the diagonal.
    /// - Returns: Whether the matrix can still be positive.
    public mutating func takeApart(_ rows: inout MutableMatrixSpan<Element>) -> Bool {
        precondition(rows.rows <= most && rows.rows <= rows.columns, "A step has fewer rows, and there are columns for all of them")
        count = rows.rows
        return count == 0 || Element._takeApart(&rows, into: &self)
    }
    /// What the step does to other rows: it takes away what some columns of its own rows, as rows, make with all from there on.
    /// - Parameters:
    ///   - others: With the same columns as the rows of the step.
    ///   - rows: Those of the step.
    ///   - after: How many rows there are between those of the step and the first of the others.
    public func update(_ others: inout MutableMatrixSpan<Element>, by rows: MatrixSpan<Element>, after: Int = 0) {
        precondition(rows.rows == count && others.columns == rows.columns && after >= 0 && count + after + others.rows <= rows.columns, "These aren't the rows of the step")
        if others.rows > 0 && count > 0 { Element._update(&others, by: rows, after: after, self) }
    }
    /// Solves with the rows of the step alone: on the way down with the triangle turned, and on the way up with the one that is there.
    public func solve(_ b: inout MutableMatrixSpan<Element>, by rows: MatrixSpan<Element>, goesDown: Bool) {
        precondition(b.rows == count && rows.rows == count, "There is a row for each of the step")
        if b.rows > 0 && b.columns > 0 { Element._solve(&b, rows[0..<count, 0..<count], (goesDown ? down : up).span, isTurned: goesDown, goesDown: goesDown) }
    }
}

// MARK: How

extension Triangles {
    /// What the small squares on the diagonal of so many rows need.
    static func room(_ rows: Int) -> Int { (rows + side - 1) / side * side * side }
}
extension MutableSpan where Element: TiledElement {
    /// Turns each of the small squares on the diagonal.
    fileprivate mutating func turnSquares(_ rows: Int) {
        for i in Swift.stride(from: 0, to: rows, by: Triangles<Element>.side) { turnOver(Part(at: i * Triangles<Element>.side, rows: Triangles<Element>.side, columns: Triangles<Element>.side, stride: Triangles<Element>.side)) }
    }
}

extension LUStep where Element: TiledElement {
    mutating func take(_ all: inout MutableMatrixSpan<Element>) {
        let n = all.rows, whole = all.whole, needed = LU<Element>.room(n, of: all.columns)
        if work.count < needed { work = Room(needed) }
        var a = down.taken(), b = up.taken(), c = work.taken()
        defer { down = a; up = b; work = c }
        var down = a.mutableSpan, up = b.mutableSpan, room = c.mutableSpan, moves = order.mutableSpan
        isSingular = !LU<Element>.columns(&all.numbers, whole, 0..<n, &down, &up, &room, &moves)
    }
    func change(_ others: inout MutableMatrixSpan<Element>, by columns: MatrixSpan<Element>) {
        let n = count, whole = others.whole, high = 256, side = Room<Element>.stride(high)
        var from = [Int](), to = from
        for k in 0..<n where order[k] != k { from.append(k); to.append(order[k]) }
        var room = Room<Element>(n * side)
        // So many at a time that what they need stays close.
        for top in stride(from: 0, to: others.rows, by: high) {
            let some = top..<min(top + high, others.rows), first = whole[some, 0..<n], turned = Part(rows: n, columns: some.count, stride: side)
            for r in some {
                var row = others.numbers._mutatingExtracting(whole.row(r))
                for i in from.indices { row.swapAt(from[i], to[i]) }
            }
            // The upper rows, as rows, are solved for from the top down.
            do {
                var work = room.mutableSpan
                work.turn(MatrixSpan(others.numbers.span, first), to: turned)
                work.solve(columns[0..<n, 0..<n], 0..<n, turned, down.span)
            }
            others.numbers.turn(MatrixSpan(room.span, turned), to: first)
            if n < whole.columns { others.numbers.add(turned: MatrixSpan(room.span, turned), columns[0..<n, n..<whole.columns], to: whole[some, n..<whole.columns], .minus) }
        }
    }
}

extension CholeskyStep where Element: TiledElement {
    mutating func take(_ all: inout MutableMatrixSpan<Element>) -> Bool {
        let n = all.rows, whole = all.whole
        var room = down.taken()
        defer { down = room }
        do {
            var squares = room.mutableSpan
            guard Triangles<Element>.root(&all.numbers, &squares, whole, 0..<n) else { return false }
        }
        all.numbers.solve(whole, 0..<n, whole[0..<n, n..<whole.columns], room.span)
        up = room
        var turned = up.mutableSpan
        turned.turnSquares(n)
        return true
    }
    func change(_ others: inout MutableMatrixSpan<Element>, by rows: MatrixSpan<Element>, after: Int) {
        let n = count, whole = others.whole
        for top in stride(from: 0, to: others.rows, by: 256) {
            let some = top..<min(top + 256, others.rows), from = n + after + top, columns = from..<whole.columns
            others.numbers.add(turned: rows[0..<n, from..<from + some.count], rows[0..<n, columns], to: whole[some, columns], [.minus, .upper])
        }
    }
}

extension MutableMatrixSpan where Element: TiledElement {
    mutating func solve(_ square: MatrixSpan<Element>, _ undone: Span<Element>, isTurned: Bool, goesDown: Bool) { numbers.solve(square, 0..<rows, whole, undone, isTurned: isTurned, goesDown: goesDown) }
}

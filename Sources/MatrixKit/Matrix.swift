// MatrixKit/Matrix.swift
// Matrices whose size is part of their type, and such as are elsewhere already.

/// A matrix of so many rows and columns, of `Float` or `Double`.
///
///     let looks = Matrix<256, 512, Float> { row, column in Float(row * column) }
///     let words = Matrix<512, 64, Float>(repeating: 1)
///     let both = looks * words        // a Matrix<256, 64, Float>. `words * looks` doesn't compile.
///
/// For numbers that are elsewhere already, or sizes that nobody knows before the program runs, there is ``MatrixSpan``.
public struct Matrix<let rows: Int, let columns: Int, Element: MatrixElement>: Equatable, Sendable {
    /// One row after another.
    public private(set) var values: [Element]

    public init(repeating value: Element = 0) { values = [Element](repeating: value, count: rows * columns) }
    /// - Parameter value: Is asked for each row and column.
    public init(_ value: (_ row: Int, _ column: Int) -> Element) {
        values = [Element](capacity: rows * columns) { all in for r in 0..<rows { for c in 0..<columns { all.append(value(r, c)) } } }
    }
    /// - Parameter values: One row after another. There must be as many as the matrix has.
    public init(_ values: [Element]) {
        precondition(values.count == rows * columns, "The matrix has another size")
        self.values = values
    }

    public subscript(row: Int, column: Int) -> Element {
        get { precondition(column >= 0 && column < columns); return values[row * columns + column] }
        set { precondition(column >= 0 && column < columns); values[row * columns + column] = newValue }
    }
    public var transposed: Matrix<columns, rows, Element> { Matrix<columns, rows, Element> { r, c in values[c * columns + r] } }
    /// To read it, or to give it to `add(product:_:)`.
    public var span: MatrixSpan<Element> { @_lifetime(borrow self) get { MatrixSpan(values.span, rows: rows, columns: columns) } }

    /// Adds a product, without a matrix in between.
    public mutating func add<let inner: Int>(product a: borrowing Matrix<rows, inner, Element>, _ b: borrowing Matrix<inner, columns, Element>) {
        var all = values.mutableSpan
        all.add(product: a.span, b.span)
    }
    public static func * <let inner: Int>(a: borrowing Matrix<rows, inner, Element>, b: borrowing Matrix<inner, columns, Element>) -> Matrix {
        var c = Matrix()
        c.add(product: a, b)
        return c
    }
    public static func + (a: Matrix, b: Matrix) -> Matrix {
        var c = a
        for i in c.values.indices { c.values[i] += b.values[i] }
        return c
    }
}

/// Numbers in rows and columns, wherever they are.
public struct MatrixSpan<Element: MatrixElement>: ~Escapable, Sendable {
    let numbers: Span<Element>
    public let rows: Int, columns: Int
    /// How many numbers lie between the beginnings of two rows.
    public let stride: Int

    /// - Parameters:
    ///   - numbers: One row after another.
    ///   - stride: How many numbers lie between the beginnings of two rows, if that is more than a row has.
    @_lifetime(copy numbers)
    public init(_ numbers: Span<Element>, rows: Int, columns: Int, stride: Int? = nil) {
        let s = stride ?? columns
        precondition(rows >= 0 && columns >= 0 && s >= columns && (rows == 0 || (rows - 1) * s + columns <= numbers.count), "There are fewer numbers than that")
        self.numbers = numbers; self.rows = rows; self.columns = columns; self.stride = s
    }
    /// Some of the rows. So several tasks can each make a part of a product.
    @_lifetime(copy self)
    public func rows(_ some: Range<Int>) -> MatrixSpan {
        precondition(some.lowerBound >= 0 && some.upperBound <= rows, "The matrix has fewer rows")
        return MatrixSpan(numbers.extracting(droppingFirst: min(some.lowerBound * stride, numbers.count)), rows: some.count, columns: columns, stride: stride)
    }
    /// A part of the matrix: some of its rows, and of those some columns.
    ///
    ///     let corner = a[0..<4, 0..<4]
    public subscript(_ r: Range<Int>, _ c: Range<Int>) -> MatrixSpan {
        @_lifetime(copy self) get {
            precondition(r.lowerBound >= 0 && r.upperBound <= rows && c.lowerBound >= 0 && c.upperBound <= columns, "The matrix is smaller")
            return MatrixSpan(numbers.extracting(droppingFirst: min(r.lowerBound * stride + c.lowerBound, numbers.count)), rows: r.count, columns: c.count, stride: stride)
        }
    }
    /// The same with what is open in a range: `a[4..., ..<8]` goes down to the last row.
    public subscript(_ r: some RangeExpression<Int>, _ c: some RangeExpression<Int>) -> MatrixSpan { @_lifetime(copy self) get { self[r.relative(to: 0..<rows), c.relative(to: 0..<columns)] } }
    public subscript(row: Int, column: Int) -> Element {
        precondition(row >= 0 && row < rows && column >= 0 && column < columns)
        return numbers[row * stride + column]
    }
    /// The same numbers with its rows as columns. Nothing is copied.
    public var transposed: TransposedMatrixSpan<Element> { @_lifetime(copy self) get { TransposedMatrixSpan(transposed: self) } }
}

/// Numbers in rows and columns that can be changed, wherever they are.
///
///     var c = MutableMatrixSpan(numbers.mutableSpan, rows: n, columns: n)
///     var lower = c[n / 2..<n, 0..<n]                 // some of it, for as long as nobody uses the rest
///     lower.subtract(product: a, b)
public struct MutableMatrixSpan<Element: MatrixElement>: ~Copyable, ~Escapable {
    var numbers: MutableSpan<Element>
    public let rows: Int, columns: Int
    /// How many numbers lie between the beginnings of two rows.
    public let stride: Int

    /// - Parameters:
    ///   - numbers: One row after another.
    ///   - stride: How many numbers lie between the beginnings of two rows, if that is more than a row has.
    @_lifetime(copy numbers)
    public init(_ numbers: consuming MutableSpan<Element>, rows: Int, columns: Int, stride: Int? = nil) {
        let s = stride ?? columns
        precondition(rows >= 0 && columns >= 0 && s >= columns && (rows == 0 || (rows - 1) * s + columns <= numbers.count), "There are fewer numbers than that")
        self.numbers = numbers; self.rows = rows; self.columns = columns; self.stride = s
    }
    /// The same for numbers that somebody lends, such as the part of a loop over parts.
    @_lifetime(&numbers)
    public init(_ numbers: inout MutableSpan<Element>, rows: Int, columns: Int, stride: Int? = nil) { self.init(numbers._mutatingExtracting(0..<numbers.count), rows: rows, columns: columns, stride: stride) }
    /// The same for reading.
    public var span: MatrixSpan<Element> { @_lifetime(borrow self) get { MatrixSpan(numbers.span, rows: rows, columns: columns, stride: stride) } }
    /// A part of the matrix: some of its rows, and of those some columns.
    public subscript(_ r: Range<Int>, _ c: Range<Int>) -> MutableMatrixSpan {
        @_lifetime(&self) mutating get {
            precondition(r.lowerBound >= 0 && r.upperBound <= rows && c.lowerBound >= 0 && c.upperBound <= columns, "The matrix is smaller")
            let from = min(r.lowerBound * stride + c.lowerBound, numbers.count)
            return MutableMatrixSpan(numbers._mutatingExtracting(droppingFirst: from), rows: r.count, columns: c.count, stride: stride)
        }
    }
    /// The same with what is open in a range: `a[4..., ..<8]` goes down to the last row.
    public subscript(_ r: some RangeExpression<Int>, _ c: some RangeExpression<Int>) -> MutableMatrixSpan { @_lifetime(&self) mutating get { self[r.relative(to: 0..<rows), c.relative(to: 0..<columns)] } }
    public subscript(row: Int, column: Int) -> Element {
        get { precondition(row >= 0 && row < rows && column >= 0 && column < columns); return numbers[row * stride + column] }
        set { precondition(row >= 0 && row < rows && column >= 0 && column < columns); numbers[row * stride + column] = newValue }
    }
    /// Makes all numbers the same.
    public mutating func update(repeating value: Element) {
        for r in 0..<rows { var row = numbers._mutatingExtracting(r * stride..<r * stride + columns); row.update(repeating: value) }
    }
    /// Copies another matrix of the same size.
    public mutating func set(to a: MatrixSpan<Element>) {
        precondition(a.rows == rows && a.columns == columns, "The matrix has another size")
        if rows > 0 && columns > 0 { Element._set(&self, to: a, isTurned: false) }
    }
    /// The same with its rows as columns.
    ///
    ///     turned.set(to: a.transposed)
    public mutating func set(to a: TransposedMatrixSpan<Element>) {
        precondition(a.rows == rows && a.columns == columns, "The matrix has another size")
        if rows > 0 && columns > 0 { Element._set(&self, to: a.transposed, isTurned: true) }
    }
    var whole: Part { Part(rows: rows, columns: columns, stride: stride) }
}

/// A matrix whose rows are meant as columns, for the left side of a product.
public struct TransposedMatrixSpan<Element: MatrixElement>: ~Escapable, Sendable {
    /// The matrix as it lies in memory.
    public let transposed: MatrixSpan<Element>
    public var rows: Int { transposed.columns }
    public var columns: Int { transposed.rows }

    @_lifetime(copy transposed)
    init(transposed: MatrixSpan<Element>) { self.transposed = transposed }
    public subscript(row: Int, column: Int) -> Element { transposed[column, row] }
}

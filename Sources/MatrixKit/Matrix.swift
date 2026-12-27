// MatrixKit/Matrix.swift
// Matrices whose size is part of their type.

/// A matrix of so many rows and columns.
///
///     let looks = Matrix<256, 512> { row, column in Float(row * column) }
///     let words = Matrix<512, 64>(repeating: 1)
///     let both = looks * words        // a Matrix<256, 64>. `words * looks` doesn't compile.
///
/// For numbers that are elsewhere already, or sizes that nobody knows before the program runs, there is ``MatrixSpan``.
public struct Matrix<let rows: Int, let columns: Int>: Equatable, Sendable {
    /// One row after another.
    public private(set) var values: [Float]

    public init(repeating value: Float = 0) { values = [Float](repeating: value, count: rows * columns) }
    /// - Parameter value: Is asked for each row and column.
    public init(_ value: (Int, Int) -> Float) {
        values = [Float](capacity: rows * columns) { all in for r in 0..<rows { for c in 0..<columns { all.append(value(r, c)) } } }
    }
    /// - Parameter values: One row after another. There must be as many as the matrix has.
    public init(_ values: [Float]) {
        precondition(values.count == rows * columns, "The matrix has another size")
        self.values = values
    }

    public subscript(row: Int, column: Int) -> Float {
        get { precondition(column >= 0 && column < columns); return values[row * columns + column] }
        set { precondition(column >= 0 && column < columns); values[row * columns + column] = newValue }
    }
    public var transposed: Matrix<columns, rows> { Matrix<columns, rows> { r, c in values[c * columns + r] } }
    /// To read it, or to give it to `add(product:_:)`.
    public var span: MatrixSpan { @_lifetime(borrow self) get { MatrixSpan(values.span, rows: rows, columns: columns) } }

    /// Adds a product, without a matrix in between.
    public mutating func add<let inner: Int>(product a: borrowing Matrix<rows, inner>, _ b: borrowing Matrix<inner, columns>) {
        var all = values.mutableSpan
        all.add(product: a.span, b.span)
    }
    public static func * <let inner: Int>(a: borrowing Matrix<rows, inner>, b: borrowing Matrix<inner, columns>) -> Matrix {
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
public struct MatrixSpan: ~Escapable {
    @usableFromInline let numbers: RawSpan
    public let rows: Int, columns: Int
    /// How many numbers lie between the beginnings of two rows.
    public let stride: Int

    /// - Parameters:
    ///   - numbers: One row after another.
    ///   - stride: How many numbers lie between the beginnings of two rows, if that is more than a row has.
    @_lifetime(copy numbers)
    public init(_ numbers: Span<Float>, rows: Int, columns: Int, stride: Int? = nil) {
        let s = stride ?? columns
        precondition(rows >= 0 && columns >= 0 && s >= columns && (rows == 0 || (rows - 1) * s + columns <= numbers.count), "There are fewer numbers than that")
        self.numbers = numbers.bytes; self.rows = rows; self.columns = columns; self.stride = s
    }
    public subscript(row: Int, column: Int) -> Float {
        precondition(row >= 0 && row < rows && column >= 0 && column < columns)
        return numbers.load(fromByteOffset: (row * stride + column) * 4, as: Float.self)
    }
}

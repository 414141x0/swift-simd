// MatrixKit/Matrix.swift
// Matrices whose size is part of their type, plus zero-copy ~Escapable spans and hardware accelerator discovery.

import CMatrix

/// The hardware matrix or vector engine used by ``MatrixKit``.
///
/// Most callers need not specify an accelerator: multiplication automatically selects
/// ``active`` (SME2 -> SME -> Apple AMX -> SVE -> spill-free NEON).
/// Passing `.neon` explicitly enables hybrid multi-core schedulers to drive the cluster's
/// shared matrix unit on one core while sibling cores run NEON simultaneously.
public enum MatrixAccelerator: Int32, Equatable, Hashable, Sendable {
    /// ARM64 NEON (or portable SIMD fallback on non-ARM64).
    case neon = 0
    /// ARMv9 Scalable Vector Extension (vector-length-agnostic predicated loops).
    case sve  = 1
    /// Apple Silicon AMX matrix coprocessor (M1 / M2 / M3 and A13–A17).
    case amx  = 2
    /// ARMv9 Scalable Matrix Extension v1 (64-byte streaming vector length).
    case sme  = 3
    /// ARMv9 Scalable Matrix Extension 2 (Apple M4 / M5+ multi-vector streaming).
    case sme2 = 4

    /// Best hardware backend available for single-precision (`Float`) matrix products.
    public static let active: MatrixAccelerator = MatrixAccelerator(rawValue: matrix_detect_backend()) ?? .neon

    /// Best hardware backend available for double-precision (`Double`) matrix products.
    public static let activeDouble: MatrixAccelerator = matrix_has_f64_unit() ? active : .neon

    /// Native hardware vector register width in bytes (`64` for AMX/SME/SME2, `svcntb()` for SVE, `16` for NEON).
    public static let vectorBytes: Int = Int(matrix_svl_bytes())

    /// Human-readable hardware name (zero runtime reflection; pure Embedded Swift).
    public var name: String {
        switch self {
        case .sme2: "SME2"
        case .sme:  "SME"
        case .amx:  "AMX"
        case .sve:  "SVE"
        case .neon: "NEON"
        }
    }
}

/// A single-precision matrix of compile-time `rows` and `columns`.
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
    public mutating func add<let inner: Int>(product a: borrowing Matrix<rows, inner>, _ b: borrowing Matrix<inner, columns>, using accelerator: MatrixAccelerator? = nil) {
        var all = values.mutableSpan
        all.add(product: a.span, b.span, using: accelerator)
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

/// Single-precision numbers in rows and columns, wherever they are.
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

    @_lifetime(copy numbers)
    private init(raw numbers: RawSpan, rows: Int, columns: Int, stride: Int) {
        self.numbers = numbers; self.rows = rows; self.columns = columns; self.stride = stride
    }

    /// Zero-copy horizontal slice of `range` rows, ideal for parallel row-block GEMM partitioning.
    @_lifetime(copy self)
    public func rows(_ range: Range<Int>) -> MatrixSpan {
        precondition(range.lowerBound >= 0 && range.upperBound <= rows, "Row slice out of bounds")
        if range.isEmpty { return MatrixSpan(raw: numbers.extracting(first: 0), rows: 0, columns: columns, stride: stride) }
        let byteStart = range.lowerBound * stride * 4
        let byteLen = ((range.count - 1) * stride + columns) * 4
        return MatrixSpan(raw: numbers.extracting(droppingFirst: byteStart).extracting(first: byteLen), rows: range.count, columns: columns, stride: stride)
    }

    public subscript(row: Int, column: Int) -> Float {
        precondition(row >= 0 && row < rows && column >= 0 && column < columns)
        return numbers.load(fromByteOffset: (row * stride + column) * 4, as: Float.self)
    }
}

/// A double-precision (`Double`) matrix of compile-time `rows` and `columns`.
///
/// Accelerated by 32×16 outer-product tiles on Apple AMX (`fma64`), ARM SME/SME2 (`FEAT_SME_F64F64`),
/// ARM SVE, and spill-free 16-accumulator NEON FP64.
public struct DoubleMatrix<let rows: Int, let columns: Int>: Equatable, Sendable {
    /// One row after another.
    public private(set) var values: [Double]

    public init(repeating value: Double = 0) { values = [Double](repeating: value, count: rows * columns) }
    public init(_ value: (Int, Int) -> Double) {
        values = [Double](capacity: rows * columns) { all in for r in 0..<rows { for c in 0..<columns { all.append(value(r, c)) } } }
    }
    public init(_ values: [Double]) {
        precondition(values.count == rows * columns, "The matrix has another size")
        self.values = values
    }

    public subscript(row: Int, column: Int) -> Double {
        get { precondition(column >= 0 && column < columns); return values[row * columns + column] }
        set { precondition(column >= 0 && column < columns); values[row * columns + column] = newValue }
    }
    public var transposed: DoubleMatrix<columns, rows> { DoubleMatrix<columns, rows> { r, c in values[c * columns + r] } }
    public var span: DoubleMatrixSpan { @_lifetime(borrow self) get { DoubleMatrixSpan(values.span, rows: rows, columns: columns) } }

    public mutating func add<let inner: Int>(product a: borrowing DoubleMatrix<rows, inner>, _ b: borrowing DoubleMatrix<inner, columns>, using accelerator: MatrixAccelerator? = nil) {
        var all = values.mutableSpan
        all.add(product: a.span, b.span, using: accelerator)
    }
    public static func * <let inner: Int>(a: borrowing DoubleMatrix<rows, inner>, b: borrowing DoubleMatrix<inner, columns>) -> DoubleMatrix {
        var c = DoubleMatrix()
        c.add(product: a, b)
        return c
    }
    public static func + (a: DoubleMatrix, b: DoubleMatrix) -> DoubleMatrix {
        var c = a
        for i in c.values.indices { c.values[i] += b.values[i] }
        return c
    }
}

/// Double-precision numbers in rows and columns, wherever they are.
public struct DoubleMatrixSpan: ~Escapable {
    @usableFromInline let numbers: RawSpan
    public let rows: Int, columns: Int
    /// How many numbers lie between the beginnings of two rows.
    public let stride: Int

    @_lifetime(copy numbers)
    public init(_ numbers: Span<Double>, rows: Int, columns: Int, stride: Int? = nil) {
        let s = stride ?? columns
        precondition(rows >= 0 && columns >= 0 && s >= columns && (rows == 0 || (rows - 1) * s + columns <= numbers.count), "There are fewer numbers than that")
        self.numbers = numbers.bytes; self.rows = rows; self.columns = columns; self.stride = s
    }

    @_lifetime(copy numbers)
    private init(raw numbers: RawSpan, rows: Int, columns: Int, stride: Int) {
        self.numbers = numbers; self.rows = rows; self.columns = columns; self.stride = stride
    }

    /// Zero-copy horizontal slice of `range` rows, ideal for parallel row-block DGEMM partitioning.
    @_lifetime(copy self)
    public func rows(_ range: Range<Int>) -> DoubleMatrixSpan {
        precondition(range.lowerBound >= 0 && range.upperBound <= rows, "Row slice out of bounds")
        if range.isEmpty { return DoubleMatrixSpan(raw: numbers.extracting(first: 0), rows: 0, columns: columns, stride: stride) }
        let byteStart = range.lowerBound * stride * 8
        let byteLen = ((range.count - 1) * stride + columns) * 8
        return DoubleMatrixSpan(raw: numbers.extracting(droppingFirst: byteStart).extracting(first: byteLen), rows: range.count, columns: columns, stride: stride)
    }

    public subscript(row: Int, column: Int) -> Double {
        precondition(row >= 0 && row < rows && column >= 0 && column < columns)
        return numbers.load(fromByteOffset: (row * stride + column) * 8, as: Double.self)
    }
}

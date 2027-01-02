// MatrixKit/Cholesky.swift
// Equations of a symmetric matrix, which take half of the work.

/// A symmetric matrix as a product of a triangle and the same one turned. There is one only if the matrix is positive: whatever it is multiplied by from both sides, the result isn't negative.
public struct Cholesky<Element: MatrixElement>: Sendable {
    public var size: Int { triangles.size }
    fileprivate var triangles: Triangles<Element>
    /// Whether the last matrix was positive.
    public private(set) var isPositive = false

    /// - Parameter a: Only what is on the diagonal and below it is looked at. If the matrix isn't positive, this gives nil.
    public init?(_ a: MatrixSpan<Element>) {
        triangles = Triangles(size: a.rows, hasOnes: false)
        if !update(a) { return nil }
    }
    /// Takes another matrix of the same size apart, without any new memory.
    /// - Returns: Whether it is positive. If it isn't, there is nothing to solve with until another one is.
    @discardableResult public mutating func update(_ a: MatrixSpan<Element>) -> Bool {
        precondition(a.rows == a.columns, "A symmetric matrix has as many rows as columns")
        precondition(a.rows == size, "The matrix has another size")
        isPositive = size == 0 || Element._takeApart(a, into: &self)
        return isPositive
    }
    /// The triangle, one row after another. Above its diagonal are zeros.
    public var lower: [Element] {
        let n = size, all = MatrixSpan(triangles.all.span, rows: n, columns: n, stride: triangles.whole.stride)
        return [Element](capacity: n * n) { out in for r in 0..<n { for c in 0..<n { out.append(c <= r ? all[r, c] : 0) } } }
    }
    public var determinant: Element { let all = (0..<size).reduce(1) { $0 * triangles.diagonal($1) }; return all * all }
    /// Puts `x` into the place of `b`, where the matrix times `x` is `b`.
    public func solve(_ b: inout MutableSpan<Element>) {
        precondition(isPositive, "The matrix isn't positive")
        precondition(size == 0 || b.count % size == 0, "There is a row for each row of the matrix")
        if size > 0 && b.count > 0 { Element._solve(self, &b) }
    }
}

extension Cholesky where Element: TiledElement {
    mutating func takeApart(_ a: MatrixSpan<Element>) -> Bool { triangles.takeRoot(a) }
    func solveAll(_ b: inout MutableSpan<Element>) { triangles.solve(&b, Part(rows: size, columns: b.count / size, stride: b.count / size)) }
}

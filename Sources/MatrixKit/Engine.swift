// MatrixKit/Engine.swift
// What multiplies, and what it can multiply.

import CMatrix

/// What part of the processor makes a product. Nobody has to say it: ``MatrixElement/bestEngine`` is taken where there is enough to do.
public enum MatrixEngine: Sendable {
    /// The vectors that every core has for itself.
    case vectors
    /// The matrix unit (SME) that some cores share, from Apple M4 and A18 on.
    case sme
    /// The older unit (AMX) of the processors before. Apple never described it, so it is only used by programs that turn on the trait `AMX` of this package.
    case amx
}

/// `Float` and `Double`.
public protocol MatrixElement: BinaryFloatingPoint, BitwiseCopyable, Sendable {
    /// The fastest engine for large products that this processor has.
    static var bestEngine: MatrixEngine { get }
    // The product as a whole is here, so that it is made for each kind of number once, and in this module.
    static func _add(_ a: MatrixSpan<Self>, _ b: MatrixSpan<Self>, to sums: inout MutableSpan<Self>, stride: Int, engine: MatrixEngine)
    // And so are all ways to take a matrix apart.
    static func _lu(_ a: MatrixSpan<Self>) -> (parts: [Self], order: [Int], isOdd: Bool, isWhole: Bool)
    static func _cholesky(_ a: MatrixSpan<Self>) -> [Self]?
    static func _solve(_ t: [Self], _ n: Int, _ b: inout MutableSpan<Self>, _ columns: Int, after order: [Int]?, _ triangles: [_Triangle])
    static func _qr(_ a: MatrixSpan<Self>) -> (directions: [Self], upper: [Self])
    static func _axes(_ a: MatrixSpan<Self>) -> (values: [Self], directions: [Self])
    static func _stretching(_ a: MatrixSpan<Self>) -> (values: [Self], to: [Self], from: [Self])
}

#if hasFeature(Embedded)
typealias VectorElement = SIMDScalar
#else
/// Elsewhere the numbers in vectors can always be coded, and the compiler wants to hear it.
typealias VectorElement = SIMDScalar & Codable
#endif

/// What only this module needs to know about a kind of number.
protocol TiledElement: MatrixElement, VectorElement, ConvertibleFromBytes, ConvertibleToBytes {
    /// 32 bytes of them.
    associatedtype Vector: SIMD, BitwiseCopyable, ConvertibleFromBytes, ConvertibleToBytes where Vector.Scalar == Self
    associatedtype Four: BitwiseCopyable, ConvertibleFromBytes, ConvertibleToBytes = SIMD4<Self> where Four == SIMD4<Self>
    /// How many numbers wide the tiles of the matrix unit are. They are 32 high.
    static var unitColumns: Int { get }
    /// The sums of products of `a.count / 32` columns and rows. `false` if the engine can't now.
    static func unitSums(_ a: Span<Self>, _ b: Span<Self>, _ sums: inout MutableSpan<Self>, _ engine: MatrixEngine) -> Bool
}

private func best(sme: Bool) -> MatrixEngine {
    if sme { return .sme }
#if AMX
    if matrix_has_amx() { return .amx }
#endif
    return .vectors
}
// Asked for once.
private let forFloat = best(sme: matrix_has_sme()), forDouble = best(sme: matrix_has_sme_double())

extension Float: TiledElement {
    typealias Vector = SIMD8<Float>
    static var unitColumns: Int { 32 }
    public static var bestEngine: MatrixEngine { forFloat }
    static func unitSums(_ a: Span<Float>, _ b: Span<Float>, _ sums: inout MutableSpan<Float>, _ engine: MatrixEngine) -> Bool {
#if AMX
        if engine == .amx { return matrix_amx_float(a, b, &sums) }
#endif
        return matrix_sme_float(a, b, &sums)
    }
    public static func _add(_ a: MatrixSpan<Float>, _ b: MatrixSpan<Float>, to sums: inout MutableSpan<Float>, stride: Int, engine: MatrixEngine) { sums.addTiles(a, b, stride, engine) }
    public static func _lu(_ a: MatrixSpan<Float>) -> (parts: [Float], order: [Int], isOdd: Bool, isWhole: Bool) { lu(a) }
    public static func _cholesky(_ a: MatrixSpan<Float>) -> [Float]? { cholesky(a) }
    public static func _solve(_ t: [Float], _ n: Int, _ b: inout MutableSpan<Float>, _ columns: Int, after order: [Int]?, _ triangles: [_Triangle]) { solve(t, n, &b, columns, after: order, triangles) }
    public static func _qr(_ a: MatrixSpan<Float>) -> (directions: [Float], upper: [Float]) { qr(a) }
    public static func _axes(_ a: MatrixSpan<Float>) -> (values: [Float], directions: [Float]) { axes(a) }
    public static func _stretching(_ a: MatrixSpan<Float>) -> (values: [Float], to: [Float], from: [Float]) { stretching(a) }
}
extension Double: TiledElement {
    typealias Vector = SIMD4<Double>
    static var unitColumns: Int { 16 }
    public static var bestEngine: MatrixEngine { forDouble }
    static func unitSums(_ a: Span<Double>, _ b: Span<Double>, _ sums: inout MutableSpan<Double>, _ engine: MatrixEngine) -> Bool {
#if AMX
        if engine == .amx { return matrix_amx_double(a, b, &sums) }
#endif
        return matrix_sme_double(a, b, &sums)
    }
    public static func _add(_ a: MatrixSpan<Double>, _ b: MatrixSpan<Double>, to sums: inout MutableSpan<Double>, stride: Int, engine: MatrixEngine) { sums.addTiles(a, b, stride, engine) }
    public static func _lu(_ a: MatrixSpan<Double>) -> (parts: [Double], order: [Int], isOdd: Bool, isWhole: Bool) { lu(a) }
    public static func _cholesky(_ a: MatrixSpan<Double>) -> [Double]? { cholesky(a) }
    public static func _solve(_ t: [Double], _ n: Int, _ b: inout MutableSpan<Double>, _ columns: Int, after order: [Int]?, _ triangles: [_Triangle]) { solve(t, n, &b, columns, after: order, triangles) }
    public static func _qr(_ a: MatrixSpan<Double>) -> (directions: [Double], upper: [Double]) { qr(a) }
    public static func _axes(_ a: MatrixSpan<Double>) -> (values: [Double], directions: [Double]) { axes(a) }
    public static func _stretching(_ a: MatrixSpan<Double>) -> (values: [Double], to: [Double], from: [Double]) { stretching(a) }
}

// MatrixKit/Engine.swift
// What multiplies, and what it can multiply.

import CMatrix
import _Builtin_intrinsics.arm.neon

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
public protocol MatrixElement: BinaryFloatingPoint, BitwiseCopyable, ConvertibleFromBytes, ConvertibleToBytes, Sendable {
    /// The fastest engine for large products that this processor has.
    static var bestEngine: MatrixEngine { get }
    // The product as a whole is here, so that it is made for each kind of number once, and in this module. The second one is for a left matrix that is meant turned.
    static func _add(_ a: MatrixSpan<Self>, _ b: MatrixSpan<Self>, to sums: inout MutableSpan<Self>, stride: Int, isMinus: Bool, engine: MatrixEngine)
    static func _add(turned a: MatrixSpan<Self>, _ b: MatrixSpan<Self>, to sums: inout MutableSpan<Self>, stride: Int, isMinus: Bool, engine: MatrixEngine)
    // And so are all ways to take a matrix apart.
    static func _takeApart(_ a: MatrixSpan<Self>, into parts: inout LU<Self>)
    static func _takeApart(_ a: MatrixSpan<Self>, into parts: inout Cholesky<Self>) -> Bool
    static func _solve(_ parts: borrowing LU<Self>, _ b: inout MutableSpan<Self>)
    static func _solve(_ parts: borrowing Cholesky<Self>, _ b: inout MutableSpan<Self>)
    static func _set(_ out: inout MutableMatrixSpan<Self>, to a: MatrixSpan<Self>, isTurned: Bool)
    static func _takeApart(_ rows: inout MutableMatrixSpan<Self>, into step: inout LUStep<Self>)
    static func _takeApart(_ rows: inout MutableMatrixSpan<Self>, into step: inout CholeskyStep<Self>) -> Bool
    static func _update(_ others: inout MutableMatrixSpan<Self>, by rows: MatrixSpan<Self>, _ step: borrowing LUStep<Self>)
    static func _update(_ others: inout MutableMatrixSpan<Self>, by rows: MatrixSpan<Self>, after: Int, _ step: borrowing CholeskyStep<Self>)
    static func _solve(_ x: inout MutableMatrixSpan<Self>, _ square: MatrixSpan<Self>, _ undone: Span<Self>, isTurned: Bool, goesDown: Bool)
    static func _takeApart(_ a: MatrixSpan<Self>, into parts: inout QR<Self>)
    static func _directions(_ parts: borrowing QR<Self>) -> [Self]
    static func _mirror(_ b: inout MutableSpan<Self>, _ parts: borrowing QR<Self>)
    static func _takeApart(_ a: MatrixSpan<Self>, into parts: inout Axes<Self>)
    static func _takeApart(_ a: MatrixSpan<Self>, into parts: inout Stretching<Self>)
}

#if hasFeature(Embedded)
typealias VectorElement = SIMDScalar
#else
/// Elsewhere the numbers in vectors can always be coded, and the compiler wants to hear it.
typealias VectorElement = SIMDScalar & Codable
#endif

/// What only this module needs to know about a kind of number.
protocol TiledElement: MatrixElement, VectorElement {
    /// 32 bytes of them.
    associatedtype Vector: SIMD, BitwiseCopyable, ConvertibleFromBytes, ConvertibleToBytes where Vector.Scalar == Self
    associatedtype Four: BitwiseCopyable, ConvertibleFromBytes, ConvertibleToBytes = SIMD4<Self> where Four == SIMD4<Self>
    /// For each place the number of the first one, or the one of the second without its sign if that is larger.
    static func farthest(_ a: Vector, _ b: Vector) -> Vector
    static func farthest(_ a: Four, _ b: Four) -> Four
    static func largest(_ a: Vector) -> Self
    // What the matrix unit does, as sme.h says it. All are `false` if it did nothing, because somebody above uses it. The older one only multiplies and turns.
    static func unitProduct(_ left: Span<Self>, _ right: Span<Self>, _ out: inout MutableSpan<Self>, _ work: matrix_work) -> Bool
    static func unitProduct(within all: inout MutableSpan<Self>, _ left: Int, _ right: Int, _ out: Int, _ work: matrix_work) -> Bool
    static func unitProduct(_ left: Span<Self>, beside all: inout MutableSpan<Self>, _ right: Int, _ out: Int, _ work: matrix_work) -> Bool
    static func unitTurn(_ from: Span<Self>, _ out: inout MutableSpan<Self>, _ work: matrix_work) -> Bool
    static func unitTurn(within all: inout MutableSpan<Self>, _ from: Int, _ out: Int, _ work: matrix_work) -> Bool
    static func unitCopy(_ from: Span<Self>, _ out: inout MutableSpan<Self>, _ work: matrix_work) -> Bool
    static func unitTurnOver(_ all: inout MutableSpan<Self>, _ at: Int, _ rows: Int, _ stride: Int) -> Bool
    static func unitExchange(_ all: inout MutableSpan<Self>, _ places: Span<Int>, _ columns: Int) -> Bool
    static func unitSums(_ rows: Span<Self>, _ numbers: Span<Self>, _ out: inout MutableSpan<Self>, _ work: matrix_work) -> Bool
    static func unitDots(_ rows: Span<Self>, _ numbers: Span<Self>, _ out: inout MutableSpan<Self>, _ work: matrix_work) -> Bool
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
    public static var bestEngine: MatrixEngine { forFloat }
    @inline(__always) static func farthest(_ a: Vector, _ b: Vector) -> Vector { Vector(lowHalf: vmaxq_f32(a.lowHalf, vabsq_f32(b.lowHalf)), highHalf: vmaxq_f32(a.highHalf, vabsq_f32(b.highHalf))) }
    @inline(__always) static func farthest(_ a: Four, _ b: Four) -> Four { vmaxq_f32(a, vabsq_f32(b)) }
    @inline(__always) static func largest(_ a: Vector) -> Float { vmaxvq_f32(vmaxq_f32(a.lowHalf, a.highHalf)) }
    static func unitProduct(_ left: Span<Float>, _ right: Span<Float>, _ out: inout MutableSpan<Float>, _ work: matrix_work) -> Bool {
#if AMX
        if forFloat == .amx { return matrix_amx_float_product(left, right, &out, work) }
#endif
        return matrix_sme_float_product(left, right, &out, work)
    }
    static func unitProduct(within all: inout MutableSpan<Float>, _ left: Int, _ right: Int, _ out: Int, _ work: matrix_work) -> Bool {
#if AMX
        if forFloat == .amx { return matrix_amx_float_product_within(&all, left, right, out, work) }
#endif
        return matrix_sme_float_product_within(&all, left, right, out, work)
    }
    static func unitProduct(_ left: Span<Float>, beside all: inout MutableSpan<Float>, _ right: Int, _ out: Int, _ work: matrix_work) -> Bool {
#if AMX
        if forFloat == .amx { return matrix_amx_float_product_beside(left, &all, right, out, work) }
#endif
        return matrix_sme_float_product_beside(left, &all, right, out, work)
    }
    static func unitTurn(_ from: Span<Float>, _ out: inout MutableSpan<Float>, _ work: matrix_work) -> Bool {
#if AMX
        if forFloat == .amx { return matrix_amx_float_turn(from, &out, work) }
#endif
        return matrix_sme_float_turn(from, &out, work)
    }
    static func unitTurn(within all: inout MutableSpan<Float>, _ from: Int, _ out: Int, _ work: matrix_work) -> Bool {
#if AMX
        if forFloat == .amx { return matrix_amx_float_turn_within(&all, from, out, work) }
#endif
        return matrix_sme_float_turn_within(&all, from, out, work)
    }
    static func unitCopy(_ from: Span<Float>, _ out: inout MutableSpan<Float>, _ work: matrix_work) -> Bool {
#if AMX
        if forFloat == .amx { return matrix_amx_float_copy(from, &out, work) }
#endif
        return false
    }
    static func unitTurnOver(_ all: inout MutableSpan<Float>, _ at: Int, _ rows: Int, _ stride: Int) -> Bool { matrix_sme_float_turn_over(&all, at, rows, stride) }
    static func unitExchange(_ all: inout MutableSpan<Float>, _ places: Span<Int>, _ columns: Int) -> Bool { matrix_sme_float_exchange(&all, places, columns) }
    static func unitSums(_ rows: Span<Float>, _ numbers: Span<Float>, _ out: inout MutableSpan<Float>, _ work: matrix_work) -> Bool { matrix_sme_float_sums(rows, numbers, &out, work) }
    static func unitDots(_ rows: Span<Float>, _ numbers: Span<Float>, _ out: inout MutableSpan<Float>, _ work: matrix_work) -> Bool { matrix_sme_float_dots(rows, numbers, &out, work) }
    public static func _add(_ a: MatrixSpan<Float>, _ b: MatrixSpan<Float>, to sums: inout MutableSpan<Float>, stride: Int, isMinus: Bool, engine: MatrixEngine) { sums.add(a, b, stride: stride, isMinus ? .minus : [], engine: engine) }
    public static func _add(turned a: MatrixSpan<Float>, _ b: MatrixSpan<Float>, to sums: inout MutableSpan<Float>, stride: Int, isMinus: Bool, engine: MatrixEngine) { sums.add(turned: a, b, stride: stride, isMinus ? .minus : [], engine: engine) }
    public static func _takeApart(_ a: MatrixSpan<Float>, into parts: inout LU<Float>) { parts.takeApart(a) }
    public static func _takeApart(_ a: MatrixSpan<Float>, into parts: inout Cholesky<Float>) -> Bool { parts.takeApart(a) }
    public static func _solve(_ parts: borrowing LU<Float>, _ b: inout MutableSpan<Float>) { parts.solveAll(&b) }
    public static func _solve(_ parts: borrowing Cholesky<Float>, _ b: inout MutableSpan<Float>) { parts.solveAll(&b) }
    public static func _set(_ out: inout MutableMatrixSpan<Float>, to a: MatrixSpan<Float>, isTurned: Bool) { let all = out.whole; if isTurned { out.numbers.turn(a, to: all) } else { out.numbers.put(a, to: all) } }
    public static func _takeApart(_ rows: inout MutableMatrixSpan<Float>, into step: inout LUStep<Float>) { step.take(&rows) }
    public static func _takeApart(_ rows: inout MutableMatrixSpan<Float>, into step: inout CholeskyStep<Float>) -> Bool { step.take(&rows) }
    public static func _update(_ others: inout MutableMatrixSpan<Float>, by rows: MatrixSpan<Float>, _ step: borrowing LUStep<Float>) { step.change(&others, by: rows) }
    public static func _update(_ others: inout MutableMatrixSpan<Float>, by rows: MatrixSpan<Float>, after: Int, _ step: borrowing CholeskyStep<Float>) { step.change(&others, by: rows, after: after) }
    public static func _solve(_ x: inout MutableMatrixSpan<Float>, _ square: MatrixSpan<Float>, _ undone: Span<Float>, isTurned: Bool, goesDown: Bool) { x.solve(square, undone, isTurned: isTurned, goesDown: goesDown) }
    public static func _takeApart(_ a: MatrixSpan<Float>, into parts: inout QR<Float>) { parts.takeApart(a) }
    public static func _directions(_ parts: borrowing QR<Float>) -> [Float] { parts.directions() }
    public static func _mirror(_ b: inout MutableSpan<Float>, _ parts: borrowing QR<Float>) { parts.mirror(&b) }
    public static func _takeApart(_ a: MatrixSpan<Float>, into parts: inout Axes<Float>) { parts.takeApart(a) }
    public static func _takeApart(_ a: MatrixSpan<Float>, into parts: inout Stretching<Float>) { parts.takeApart(a) }
}
extension Double: TiledElement {
    typealias Vector = SIMD4<Double>
    public static var bestEngine: MatrixEngine { forDouble }
    @inline(__always) static func farthest(_ a: Vector, _ b: Vector) -> Vector { Vector(lowHalf: vmaxq_f64(a.lowHalf, vabsq_f64(b.lowHalf)), highHalf: vmaxq_f64(a.highHalf, vabsq_f64(b.highHalf))) }
    @inline(__always) static func largest(_ a: Vector) -> Double { vmaxvq_f64(vmaxq_f64(a.lowHalf, a.highHalf)) }
    static func unitProduct(_ left: Span<Double>, _ right: Span<Double>, _ out: inout MutableSpan<Double>, _ work: matrix_work) -> Bool {
#if AMX
        if forDouble == .amx { return matrix_amx_double_product(left, right, &out, work) }
#endif
        return matrix_sme_double_product(left, right, &out, work)
    }
    static func unitProduct(within all: inout MutableSpan<Double>, _ left: Int, _ right: Int, _ out: Int, _ work: matrix_work) -> Bool {
#if AMX
        if forDouble == .amx { return matrix_amx_double_product_within(&all, left, right, out, work) }
#endif
        return matrix_sme_double_product_within(&all, left, right, out, work)
    }
    static func unitProduct(_ left: Span<Double>, beside all: inout MutableSpan<Double>, _ right: Int, _ out: Int, _ work: matrix_work) -> Bool {
#if AMX
        if forDouble == .amx { return matrix_amx_double_product_beside(left, &all, right, out, work) }
#endif
        return matrix_sme_double_product_beside(left, &all, right, out, work)
    }
    static func unitTurn(_ from: Span<Double>, _ out: inout MutableSpan<Double>, _ work: matrix_work) -> Bool {
#if AMX
        if forDouble == .amx { return matrix_amx_double_turn(from, &out, work) }
#endif
        return matrix_sme_double_turn(from, &out, work)
    }
    static func unitTurn(within all: inout MutableSpan<Double>, _ from: Int, _ out: Int, _ work: matrix_work) -> Bool {
#if AMX
        if forDouble == .amx { return matrix_amx_double_turn_within(&all, from, out, work) }
#endif
        return matrix_sme_double_turn_within(&all, from, out, work)
    }
    static func unitCopy(_ from: Span<Double>, _ out: inout MutableSpan<Double>, _ work: matrix_work) -> Bool {
#if AMX
        if forDouble == .amx { return matrix_amx_double_copy(from, &out, work) }
#endif
        return false
    }
    static func unitTurnOver(_ all: inout MutableSpan<Double>, _ at: Int, _ rows: Int, _ stride: Int) -> Bool { matrix_sme_double_turn_over(&all, at, rows, stride) }
    static func unitExchange(_ all: inout MutableSpan<Double>, _ places: Span<Int>, _ columns: Int) -> Bool { matrix_sme_double_exchange(&all, places, columns) }
    static func unitSums(_ rows: Span<Double>, _ numbers: Span<Double>, _ out: inout MutableSpan<Double>, _ work: matrix_work) -> Bool { matrix_sme_double_sums(rows, numbers, &out, work) }
    static func unitDots(_ rows: Span<Double>, _ numbers: Span<Double>, _ out: inout MutableSpan<Double>, _ work: matrix_work) -> Bool { matrix_sme_double_dots(rows, numbers, &out, work) }
    public static func _add(_ a: MatrixSpan<Double>, _ b: MatrixSpan<Double>, to sums: inout MutableSpan<Double>, stride: Int, isMinus: Bool, engine: MatrixEngine) { sums.add(a, b, stride: stride, isMinus ? .minus : [], engine: engine) }
    public static func _add(turned a: MatrixSpan<Double>, _ b: MatrixSpan<Double>, to sums: inout MutableSpan<Double>, stride: Int, isMinus: Bool, engine: MatrixEngine) { sums.add(turned: a, b, stride: stride, isMinus ? .minus : [], engine: engine) }
    public static func _takeApart(_ a: MatrixSpan<Double>, into parts: inout LU<Double>) { parts.takeApart(a) }
    public static func _takeApart(_ a: MatrixSpan<Double>, into parts: inout Cholesky<Double>) -> Bool { parts.takeApart(a) }
    public static func _solve(_ parts: borrowing LU<Double>, _ b: inout MutableSpan<Double>) { parts.solveAll(&b) }
    public static func _solve(_ parts: borrowing Cholesky<Double>, _ b: inout MutableSpan<Double>) { parts.solveAll(&b) }
    public static func _set(_ out: inout MutableMatrixSpan<Double>, to a: MatrixSpan<Double>, isTurned: Bool) { let all = out.whole; if isTurned { out.numbers.turn(a, to: all) } else { out.numbers.put(a, to: all) } }
    public static func _takeApart(_ rows: inout MutableMatrixSpan<Double>, into step: inout LUStep<Double>) { step.take(&rows) }
    public static func _takeApart(_ rows: inout MutableMatrixSpan<Double>, into step: inout CholeskyStep<Double>) -> Bool { step.take(&rows) }
    public static func _update(_ others: inout MutableMatrixSpan<Double>, by rows: MatrixSpan<Double>, _ step: borrowing LUStep<Double>) { step.change(&others, by: rows) }
    public static func _update(_ others: inout MutableMatrixSpan<Double>, by rows: MatrixSpan<Double>, after: Int, _ step: borrowing CholeskyStep<Double>) { step.change(&others, by: rows, after: after) }
    public static func _solve(_ x: inout MutableMatrixSpan<Double>, _ square: MatrixSpan<Double>, _ undone: Span<Double>, isTurned: Bool, goesDown: Bool) { x.solve(square, undone, isTurned: isTurned, goesDown: goesDown) }
    public static func _takeApart(_ a: MatrixSpan<Double>, into parts: inout QR<Double>) { parts.takeApart(a) }
    public static func _directions(_ parts: borrowing QR<Double>) -> [Double] { parts.directions() }
    public static func _mirror(_ b: inout MutableSpan<Double>, _ parts: borrowing QR<Double>) { parts.mirror(&b) }
    public static func _takeApart(_ a: MatrixSpan<Double>, into parts: inout Axes<Double>) { parts.takeApart(a) }
    public static func _takeApart(_ a: MatrixSpan<Double>, into parts: inout Stretching<Double>) { parts.takeApart(a) }
}

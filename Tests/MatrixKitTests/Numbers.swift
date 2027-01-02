import MatrixKit

/// Numbers that have nothing in common, the same each time.
func some<N: MatrixElement>(_ count: Int, _ seed: UInt64 = 1) -> [N] {
    var s = seed &* 0x9E37_79B9_7F4A_7C15
    return (0..<count).map { _ in s ^= s << 13; s ^= s >> 7; s ^= s << 17; return N(Double(s >> 11) / Double(1 << 53) * 2 - 1) }
}
func product<N: MatrixElement>(_ a: [N], _ b: [N], rows: Int, inner: Int, columns: Int) -> [N] {
    var c = [N](repeating: 0, count: rows * columns), all = c.mutableSpan
    all.add(product: MatrixSpan(a.span, rows: rows, columns: inner), MatrixSpan(b.span, rows: inner, columns: columns))
    return c
}
func turned<N>(_ a: [N], rows: Int, columns: Int) -> [N] { (0..<columns).flatMap { c in (0..<rows).map { a[$0 * columns + c] } } }
/// The largest difference, in units of the last place of the largest number.
func off<N: MatrixElement>(_ a: [N], _ b: [N]) -> N {
    guard a.count == b.count else { return .infinity }
    let most = b.reduce(0) { max($0, abs($1)) }
    return zip(a, b).reduce(0) { max($0, abs($1.0 - $1.1)) } / (most == 0 ? 1 : most) / .ulpOfOne
}
func one<N: MatrixElement>(_ n: Int) -> [N] { (0..<n * n).map { $0 / n == $0 % n ? 1 : 0 } }

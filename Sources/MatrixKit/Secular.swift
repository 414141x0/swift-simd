// MatrixKit/Secular.swift
// The equation that puts two halves of a problem together.
//
// If the axes of two halves of a matrix are known, and one more row couples them, then the values of the whole are where
//
//     1 + Σ weight[j] / (pole[j] − x) = 0
//
// and the poles are the values of both halves. There is exactly one such place between each pole and the next, and one after the last. Everything here is in `Double`, whatever the matrix is made of: a value can be very close to a
// pole, and how close it is decides in which direction its axis points. So no place is ever written down as a number, but as the distance from the pole that is nearest.

/// Where a sum of fractions is zero.
struct Secular: ~Copyable {
    /// From the least to the most, and no two are the same.
    private(set) var poles: [Double]
    /// What the directions are made of. It begins as the numbers that couple both halves, and ends as those for which the places that were found are exactly right.
    private(set) var weights: [Double]
    /// Whether the poles are the squares of `poles`, as they are for singular values. They aren't squared, because of what that would do to small ones.
    private let isSquared: Bool
    /// For each place the nearest pole, how large that is, and how far the place is from there.
    private var near: [Int], from: [Double], shift: [Double]
    private var gaps: [Double], squares: [Double]

    var count: Int { poles.count }

    /// - Parameters:
    ///   - factor: What the squares of all weights are multiplied by.
    ///   - precision: A place is found if a step is smaller than that, as a part of the distance to the pole. Each step gets about twice as many digits right as the one before.
    init(poles: [Double], weights: [Double], factor: Double, isSquared: Bool, precision: Double) {
        let k = poles.count
        self.poles = poles; self.weights = weights; self.isSquared = isSquared
        near = [Int](repeating: 0, count: k); from = poles; shift = [Double](repeating: 0, count: k); gaps = shift; squares = weights.map { factor * $0 * $0 }
        for i in 0..<k { find(i, precision) }
    }

    /// How far one pole is from another.
    @inline(__always) private func gap(_ j: Int, _ i: Int) -> Double { isSquared ? (poles[j] - poles[i]) * (poles[j] + poles[i]) : poles[j] - poles[i] }
    /// A value: a place, or the root of it.
    func value(_ i: Int) -> Double {
        let pole = from[i]
        return isSquared ? pole + shift[i] / (pole + (pole * pole + shift[i]).squareRoot()) : pole + shift[i]
    }

    // MARK: Finding a place

    /// Writes down how far each pole is from one of them.
    private mutating func measure(from pole: Int) {
        typealias V = SIMD4<Double>
        let own = poles[pole], isSquared = isSquared, size = poles.count * 8, poles = poles.span.bytes
        var row = gaps.mutableSpan, out = row.mutableBytes, i = 0
        while i + 32 <= size { let p = poles.load(fromByteOffset: i, as: V.self), d = p - own; out.storeBytes(of: isSquared ? d * (p + own) : d, toByteOffset: i, as: V.self); i += 32 }
        while i < size { let p = poles.load(fromByteOffset: i, as: Double.self), d = p - own; out.storeBytes(of: isSquared ? d * (p + own) : d, toByteOffset: i, as: Double.self); i += 8 }
    }

    /// The sum of some fractions at a place, and how steep it is there.
    @inline(__always) private static func sum(_ gaps: Span<Double>, _ squares: Span<Double>, _ range: Range<Int>, _ x: Double) -> (sum: Double, slope: Double) {
        typealias V = SIMD4<Double>
        let count = range.count, gaps = gaps.extracting(range).bytes, squares = squares.extracting(range).bytes
        var a = V(), b = a, c = a, d = a, i = 0
        while i + 64 <= count * 8 {
            let one = 1 / (gaps.load(fromByteOffset: i, as: V.self) - x), two = 1 / (gaps.load(fromByteOffset: i + 32, as: V.self) - x)
            let m = squares.load(fromByteOffset: i, as: V.self) * one, n = squares.load(fromByteOffset: i + 32, as: V.self) * two
            a += m; b += n; c.addProduct(m, one); d.addProduct(n, two)
            i += 64
        }
        var sum = (a + b).sum(), slope = (c + d).sum()
        while i < count * 8 {
            let one = 1 / (gaps.load(fromByteOffset: i, as: Double.self) - x), m = squares.load(fromByteOffset: i, as: Double.self) * one
            sum += m; slope += m * one
            i += 8
        }
        return (sum, slope)
    }
    /// Where c + a / (p − x) + b / (q − x) is zero, for p < q: between the two, or behind both.
    @inline(__always) private static func zero(_ c: Double, _ a: Double, _ p: Double, _ b: Double, _ q: Double, isBehind: Bool) -> Double {
        let s = c * (p + q) + a + b, t = c * p * q + a * q + b * p, root = max(s * s - 4 * c * t, 0).squareRoot()
        if isBehind { return s >= 0 ? (s + root) / (2 * c) : 2 * t / (s - root) }
        return s <= 0 ? (s - root) / (2 * c) : 2 * t / (s + root)
    }
    /// Takes two fractions as they are, and puts a number in the place of all others. That is solved, and then again with what it gives.
    private mutating func find(_ i: Int, _ precision: Double) {
        let k = count, isLast = i == k - 1
        if k == 1 { shift[0] = squares[0]; return }
        // The two poles around the place. After the last one there is none, and so it is the last two.
        let p = isLast ? k - 2 : i, q = p + 1
        var low = 0.0, high = 0.0, x = 0.0, pole = q
        do {
            let wide = isLast ? squares.reduce(0, +) : gap(q, p), middle = wide / 2
            measure(from: isLast ? q : p)
            let before = Self.sum(gaps.span, squares.span, 0..<p, middle).sum, after = q + 1 < k ? Self.sum(gaps.span, squares.span, q + 1..<k, middle).sum : 0
            let others = 1 + before + after, all = others + squares[p] / (gaps[p] - middle) + squares[q] / (gaps[q] - middle)
            if isLast {
                (low, high) = all > 0 ? (0, middle) : (middle, wide)
                x = Self.zero(others, squares[p], gaps[p], squares[q], 0, isBehind: true)
            } else {
                // The nearer one of both is where distances are counted from.
                pole = all > 0 ? p : q
                (low, high) = all > 0 ? (0, middle) : (-middle, 0)
                if pole == q { measure(from: q) }
                x = Self.zero(others, squares[p], gaps[p], squares[q], gaps[q], isBehind: false)
            }
        }
        func halfway() -> Double { low == 0 ? high / 16 : high == 0 ? low / 16 : (low + high) / 2 }
        if !(x > low && x < high) { x = halfway() }
        for _ in 0..<80 {
            let left = Self.sum(gaps.span, squares.span, 0..<q, x), right = Self.sum(gaps.span, squares.span, q..<k, x), all = 1 + left.sum + right.sum
            if all == 0 || abs(all) <= 8 * .ulpOfOne * (1 + right.sum.magnitude + left.sum.magnitude + abs(x) * (left.slope + right.slope)) { break }
            if all < 0 { low = x } else { high = x }
            // Each side becomes one fraction, as high and as steep as all of them together are here.
            let a = gaps[p] - x, b = gaps[q] - x
            let c = 1 + (left.sum - left.slope * a) + (isLast ? 0 : right.sum - right.slope * b)
            var next = x + Self.zero(c, left.slope * a * a, a, isLast ? squares[q] : right.slope * b * b, b, isBehind: isLast)
            if !(next > low && next < high) { next = halfway() }
            let step = abs(next - x)
            x = next
            // The next step would be about as large as the square of this one.
            if step <= precision * abs(x) { break }
        }
        near[i] = pole; from[i] = poles[pole]; shift[i] = x
    }

    // MARK: Directions

    /// Changes the weights a little, so that the places are exactly where they were found. The directions that come from these are at right angles, however close two values are to each other.
    mutating func makeExact() {
        let k = count
        var all = [Double](repeating: 1, count: k)
        for i in 0..<k {
            let pole = from[i], x = shift[i], own = poles[i]
            func part(_ range: Range<Int>, _ all: inout MutableSpan<Double>) {
                typealias V = SIMD4<Double>
                let from = poles.span.extracting(range).bytes, size = range.count * 8
                var row = all._mutatingExtracting(range), out = row.mutableBytes, j = 0
                if isSquared {
                    while j + 32 <= size { let p = from.load(fromByteOffset: j, as: V.self); out.storeBytes(of: out.bytes.load(fromByteOffset: j, as: V.self) * (((p - pole) * (p + pole) - x) / ((p - own) * (p + own))), toByteOffset: j, as: V.self); j += 32 }
                    while j < size { let p = from.load(fromByteOffset: j, as: Double.self); out.storeBytes(of: out.bytes.load(fromByteOffset: j, as: Double.self) * (((p - pole) * (p + pole) - x) / ((p - own) * (p + own))), toByteOffset: j, as: Double.self); j += 8 }
                } else {
                    while j + 32 <= size { let p = from.load(fromByteOffset: j, as: V.self); out.storeBytes(of: out.bytes.load(fromByteOffset: j, as: V.self) * ((p - pole - x) / (p - own)), toByteOffset: j, as: V.self); j += 32 }
                    while j < size { let p = from.load(fromByteOffset: j, as: Double.self); out.storeBytes(of: out.bytes.load(fromByteOffset: j, as: Double.self) * ((p - pole - x) / (p - own)), toByteOffset: j, as: Double.self); j += 8 }
                }
            }
            var span = all.mutableSpan
            part(0..<i, &span); part(i + 1..<k, &span)
            span[i] *= x - gap(i, near[i])
        }
        for i in 0..<k { weights[i] = abs(all[i]).squareRoot() * (weights[i] < 0 ? -1 : 1) }
    }
    /// The part that belongs to a pole in each of the directions: its weight divided by the distance to each place.
    /// - Parameter scale: What it is multiplied by.
    func parts(of j: Int, times scale: Double = 1, _ out: inout MutableSpan<Double>) {
        typealias V = SIMD4<Double>
        let pole = poles[j], weight = weights[j] * scale, size = count * 8, near = from.span.extracting(first: count).bytes, shift = shift.span.extracting(first: count).bytes
        var row = out._mutatingExtracting(first: count), out = row.mutableBytes, i = 0
        @inline(__always) func distance(_ i: Int) -> V {
            let p = near.load(fromByteOffset: i, as: V.self), x = shift.load(fromByteOffset: i, as: V.self)
            return isSquared ? (pole - p) * (pole + p) - x : pole - p - x
        }
        while i + 32 <= size { out.storeBytes(of: weight / distance(i), toByteOffset: i, as: V.self); i += 32 }
        while i < size {
            let p = near.load(fromByteOffset: i, as: Double.self), x = shift.load(fromByteOffset: i, as: Double.self)
            out.storeBytes(of: weight / ((isSquared ? (pole - p) * (pole + p) : pole - p) - x), toByteOffset: i, as: Double.self)
            i += 8
        }
    }
}

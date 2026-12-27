// Logarithms, powers, roots and angles of eight numbers at once, right to about one part in a million, and of single numbers, right to
// about the last digits of a `Double`. None of it needs a C library.

extension SIMD8<Float> {
    /// `self · b + c` in one step.
    @inlinable @inline(__always)
    public func times(_ b: SIMD8<Float>, plus c: Float) -> SIMD8<Float> { SIMD8(repeating: c).addingProduct(self, b) }
    @inlinable @inline(__always)
    public func times(_ b: Float, plus c: Float) -> SIMD8<Float> { SIMD8(repeating: c).addingProduct(self, b) }

    /// The numbers whose bits these are.
    @inlinable @inline(__always)
    public init(bits b: SIMD8<UInt32>) {
        self.init(Float(bitPattern: b[0]), Float(bitPattern: b[1]), Float(bitPattern: b[2]), Float(bitPattern: b[3]),
                  Float(bitPattern: b[4]), Float(bitPattern: b[5]), Float(bitPattern: b[6]), Float(bitPattern: b[7]))
    }
    @inlinable @inline(__always)
    public var bits: SIMD8<UInt32> {
        SIMD8<UInt32>(self[0].bitPattern, self[1].bitPattern, self[2].bitPattern, self[3].bitPattern,
                      self[4].bitPattern, self[5].bitPattern, self[6].bitPattern, self[7].bitPattern)
    }
    @inlinable @inline(__always)
    public var magnitudes: SIMD8<Float> { SIMD8(bits: bits & 0x7FFF_FFFF) }
    /// These numbers with the signs of others.
    @inlinable @inline(__always)
    public func signed(as o: SIMD8<Float>) -> SIMD8<Float> { SIMD8(bits: bits & 0x7FFF_FFFF | o.bits & 0x8000_0000) }

    /// Logarithms to base 2. The numbers have to be more than zero. Zero counts as the smallest number there is.
    @inlinable @inline(__always)
    public func log2() -> SIMD8<Float> {
        let b = greater(SIMD8(repeating: .leastNormalMagnitude)).bits
        // Parts from the root of a half to the root of two, whose logarithms are small, and how often to double them.
        let e = (b &- 0x3F35_04F3) & 0xFF80_0000, m = SIMD8(bits: b &- e)
        let doublings = SIMD8<Float>(SIMD8<Int32>(truncatingIfNeeded: e) &>> 23)
        let t = (m - 1) / (m + 1), z = t * t
        var s = z.times(0.33956691, plus: 0.41175024)
        s = s.times(z, plus: 0.57708192)
        s = s.times(z, plus: 0.96179668)
        s = s.times(z, plus: 2.88539008)
        return doublings + t * s
    }
    /// 2 to the power of each.
    @inlinable @inline(__always)
    public func exp2() -> SIMD8<Float> {
        let x = greater(SIMD8(repeating: -126)).lesser(SIMD8(repeating: 127.999))
        // Added to this, a number ends up rounded in the lowest bits.
        let shifted = x + 12_582_912, r = x - (shifted - 12_582_912)
        var p = r.times(1.52019123e-5, plus: 1.54692915e-4)
        p = p.times(r, plus: 1.33339226e-3)
        p = p.times(r, plus: 9.61802725e-3)
        p = p.times(r, plus: 5.55041035e-2)
        p = p.times(r, plus: 2.40226512e-1)
        p = p.times(r, plus: 6.93147181e-1)
        p = p.times(r, plus: 1)
        return SIMD8(bits: p.bits &+ (shifted.bits &<< 23))
    }
    /// Each to a power. What is not more than zero gives zero.
    @inlinable @inline(__always)
    public func power(_ p: SIMD8<Float>) -> SIMD8<Float> { (log2() * p).exp2().replacing(with: 0, where: self .<= 0) }
    @inlinable @inline(__always)
    public func power(_ p: Float) -> SIMD8<Float> { power(SIMD8(repeating: p)) }

    /// Cube roots, those of negative numbers as well.
    @inlinable @inline(__always)
    public func cubeRoot() -> SIMD8<Float> {
        let a = magnitudes
        // The bits of a number are about its logarithm: a third of them is a good guess, and each step of Halley's makes three times as many digits right.
        let third = SIMD8<Float>(SIMD8<Int32>(truncatingIfNeeded: a.bits &>> 8)) * (1 / 3 as Float) + (2_773_300 + 8_388_608)
        var y = SIMD8(bits: (third.bits & 0x7F_FFFF) &<< 8)
        for _ in 0..<2 { let q = y * y * y; y = y * (q + a + a) / (q + q + a) }
        return y.replacing(with: 0, where: a .== 0).signed(as: self)
    }

    /// Of angles in radians, up to some thousands.
    @inlinable @inline(__always)
    public func sineAndCosine() -> (sine: SIMD8<Float>, cosine: SIMD8<Float>) {
        let shifted = self * 0.636619772 + 12_582_912, q = shifted - 12_582_912
        // A quarter of a turn is not exactly a number. It is taken off in two parts.
        let r = (self - q * 1.5703125) - q * 4.83826795e-4, z = r * r
        var s = z.times(2.71714918e-6, plus: -1.98391781e-4)
        s = s.times(z, plus: 8.33332869e-3)
        s = s.times(z, plus: -0.16666667)
        s = r + r * z * s
        var c = z.times(2.4372634e-5, plus: -1.38865289e-3)
        c = c.times(z, plus: 4.16666132e-2)
        c = 1 - z * 0.5 + z * z * c
        let turns = shifted.bits, isOdd = (turns & 1) .== 1
        let sine = s.replacing(with: c, where: isOdd), cosine = c.replacing(with: s, where: isOdd)
        return (SIMD8(bits: sine.bits ^ ((turns & 2) &<< 30)), SIMD8(bits: cosine.bits ^ (((turns &+ 1) & 2) &<< 30)))
    }
    /// The angles of directions, from -π to π.
    @inlinable @inline(__always)
    public static func angle(y: SIMD8<Float>, x: SIMD8<Float>) -> SIMD8<Float> {
        let ax = x.magnitudes, ay = y.magnitudes, isSteep = ay .> ax
        let low = ax.lesser(ay), high = ax.greater(ay)
        // Half the angle first: its tangent is less than 0.42, and a short series is enough.
        let t = low / (high + (low * low + high * high).squareRoot()).greater(SIMD8(repeating: .leastNormalMagnitude)), z = t * t
        var a = z.times(0.04714452, plus: -0.0845987)
        a = a.times(z, plus: 0.11041204)
        a = a.times(z, plus: -0.14281653)
        a = a.times(z, plus: 0.19999886)
        a = a.times(z, plus: -0.33333332)
        a = (a * z * t + t) * 2
        a.replace(with: Float.pi / 2 - a, where: isSteep)
        a.replace(with: Float.pi - a, where: x .< 0)
        return a.signed(as: y)
    }
}

/// The same for single numbers, right to about the last digits.
public enum Maths {
    /// For numbers more than zero.
    public static func log2(_ x: Double) -> Double {
        if x <= 0 { return -.infinity }
        var m = x.significand, e = Double(x.exponent)
        if m > 1.4142135623730951 { m /= 2; e += 1 }
        let t = (m - 1) / (m + 1), z = t * t
        var log = 1.0 / 21
        for k in [19.0, 17, 15, 13, 11, 9, 7, 5, 3, 1] { log = log * z + 1 / k }
        return e + 2 * t * log * 1.4426950408889634
    }
    public static func exp2(_ x: Double) -> Double {
        if x.isNaN { return x }
        let whole = x.rounded()
        guard whole.magnitude < 1000 else { return whole > 0 ? .infinity : 0 }
        let r = (x - whole) * 0.6931471805599453
        var v = 1.0
        for k in stride(from: 14.0, to: 0, by: -1) { v = 1 + v * r / k }
        return v * Double(sign: .plus, exponent: Int(whole), significand: 1)
    }
    public static func log(_ x: Double) -> Double { log2(x) * 0.6931471805599453 }
    public static func exp(_ x: Double) -> Double { exp2(x * 1.4426950408889634) }
    /// `x` to the power of `p`, for `x` not less than zero.
    public static func power(_ x: Double, _ p: Double) -> Double { x <= 0 ? p == 0 ? 1 : 0 : exp2(log2(x) * p) }
    public static func cubeRoot(_ x: Double) -> Double {
        if x == 0 { return 0 }
        let a = x.magnitude, y = exp2(log2(a) / 3), z = y - (y * y * y - a) / (3 * y * y)
        return x < 0 ? -z : z
    }

    public static func sineAndCosine(_ angle: Double) -> (sine: Double, cosine: Double) {
        let quarter = (angle * (2 / Double.pi)).rounded()
        guard quarter.magnitude < 1e9 else { return (0, 1) }
        // A quarter of a turn is not exactly a number, so what is missing is taken off afterwards.
        let r = angle.addingProduct(-quarter, Double.pi / 2) - quarter * 6.123233995736766e-17, z = r * r
        var s = -1.0 / 1_307_674_368_000, c = 1.0 / 20_922_789_888_000
        for k in [6_227_020_800.0, -39_916_800, 362_880, -5040, 120, -6] { s = s * z + 1 / k }
        for k in [-87_178_291_200.0, 479_001_600, -3_628_800, 40320, -720, 24, -2] { c = c * z + 1 / k }
        s = r + r * z * s; c = 1 + z * c
        switch Int(quarter) & 3 {
        case 0: return (s, c)
        case 1: return (c, -s)
        case 2: return (-s, -c)
        default: return (-c, s)
        }
    }
    /// The angle of a direction, from -π to π.
    public static func angle(y: Double, x: Double) -> Double {
        let ax = x.magnitude, ay = y.magnitude
        if ax + ay == 0 { return 0 }
        // The slope is halved until a short series is enough.
        var t = min(ax, ay) / max(ax, ay)
        for _ in 0..<3 { t = t / (1 + (1 + t * t).squareRoot()) }
        let z = t * t
        var a = 1.0 / 17
        for k in [-15.0, 13, -11, 9, -7, 5, -3, 1] { a = a * z + 1 / k }
        a *= t * 8
        if ay > ax { a = .pi / 2 - a }
        if x < 0 { a = .pi - a }
        return y < 0 ? -a : a
    }
}

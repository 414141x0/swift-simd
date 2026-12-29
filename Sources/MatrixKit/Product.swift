// MatrixKit/Product.swift
// Cache-blocked matrix products (FP32 SGEMM & FP64 DGEMM) across SME2, SME, Apple AMX, SVE,
// and spill-free 16-accumulator pipelined NEON microkernels — zero `unsafe` in Swift!

import CMatrix

// MARK: - Single-Precision (Float) Matrix Product

extension MutableSpan<Float> {
    /// Adds the product of two matrices to the numbers here, one row after another.
    ///
    /// Automatically dispatches to the fastest available hardware engine (``MatrixAccelerator/active``:
    /// SME2 -> SME -> Apple AMX -> SVE -> spill-free NEON) unless `using` explicitly selects one
    /// (for instance `.neon` on sibling cores in a hybrid matrix-unit + NEON parallel scheduler).
    /// - Parameters:
    ///   - stride: How many numbers lie between the beginnings of two rows, if more than `b.columns`.
    ///   - accelerator: Optional override; `nil` chooses ``MatrixAccelerator/active``.
    public mutating func add(product a: MatrixSpan, _ b: MatrixSpan, stride: Int? = nil, using accelerator: MatrixAccelerator? = nil) {
        let rows = a.rows, columns = b.columns, stride = stride ?? columns
        precondition(a.columns == b.rows, "The left one needs as many columns as the right one has rows")
        precondition(stride >= columns && (rows == 0 || (rows - 1) * stride + columns <= count), "There is no room for the product")
        if rows == 0 || columns == 0 || a.columns == 0 { return }
        let work = rows * columns * a.columns
        if work <= Tile32.few { return addDirectly(a, b, stride) }

        let chosen = accelerator ?? MatrixAccelerator.active
        let useUnit = chosen != .neon && work >= Tile32.many
        let tile = useUnit ? Tile32.unit(chosen) : Tile32.vectors

        var left: [Float] = [], right: [Float] = [], sums = [Float](repeating: 0, count: tile.rows * tile.columns)
        for z in Swift.stride(from: 0, to: a.columns, by: tile.depth) {
            let steps = min(tile.depth, a.columns - z)
            b.lay(&right, z..<z + steps, tile.columns)
            for top in Swift.stride(from: 0, to: rows, by: tile.height) {
                let high = min(tile.height, rows - top)
                a.stand(&left, top..<top + high, z..<z + steps, tile.rows)
                var x = 0
                while x < columns {
                    let side = right.span.extracting(droppingFirst: x * steps).extracting(first: steps * tile.columns)
                    var y = 0
                    while y < high {
                        tile.multiply(left.span.extracting(droppingFirst: y * steps).extracting(first: steps * tile.rows), side, &sums)
                        for r in 0..<min(tile.rows, high - y) {
                            let from = (top + y + r) * stride + x
                            add(sums.span.extracting(droppingFirst: r * tile.columns), to: from..<from + min(tile.columns, columns - x))
                        }
                        y += tile.rows
                    }
                    x += tile.columns
                }
            }
        }
    }

    private mutating func add(_ more: Span<Float>, to place: Range<Int>) {
        var row = _mutatingExtracting(place), out = row.mutableBytes, i = 0
        let more = more.bytes
        while i + 8 <= place.count {
            out.storeBytes(of: out.bytes.load(fromByteOffset: i * 4, as: SIMD8<Float>.self) + more.load(fromByteOffset: i * 4, as: SIMD8<Float>.self), toByteOffset: i * 4, as: SIMD8<Float>.self)
            i += 8
        }
        while i < place.count { out.storeBytes(of: out.bytes.load(fromByteOffset: i * 4, as: Float.self) + more.load(fromByteOffset: i * 4, as: Float.self), toByteOffset: i * 4, as: Float.self); i += 1 }
    }

    /// For small matrices, packing takes longer than the product.
    private mutating func addDirectly(_ a: MatrixSpan, _ b: MatrixSpan, _ stride: Int) {
        for y in 0..<a.rows {
            var row = _mutatingExtracting(y * stride..<y * stride + b.columns), out = row.mutableBytes
            for z in 0..<a.columns {
                let k = a[y, z], from = b.numbers.extracting(droppingFirst: z * b.stride * 4)
                var x = 0
                while x + 8 <= b.columns {
                    let sum = out.bytes.load(fromByteOffset: x * 4, as: SIMD8<Float>.self).addingProduct(from.load(fromByteOffset: x * 4, as: SIMD8<Float>.self), k)
                    out.storeBytes(of: sum, toByteOffset: x * 4, as: SIMD8<Float>.self)
                    x += 8
                }
                if x + 4 <= b.columns {
                    let sum = out.bytes.load(fromByteOffset: x * 4, as: SIMD4<Float>.self).addingProduct(from.load(fromByteOffset: x * 4, as: SIMD4<Float>.self), k)
                    out.storeBytes(of: sum, toByteOffset: x * 4, as: SIMD4<Float>.self)
                    x += 4
                }
                while x < b.columns { out.storeBytes(of: out.bytes.load(fromByteOffset: x * 4, as: Float.self) + k * from.load(fromByteOffset: x * 4, as: Float.self), toByteOffset: x * 4, as: Float.self); x += 1 }
            }
        }
    }
}

extension MatrixSpan {
    /// Packs `b` row panels (`wide` floats per step) contiguously for L1 streaming.
    fileprivate func lay(_ to: inout [Float], _ part: Range<Int>, _ wide: Int) {
        let size = (columns + wide - 1) / wide * wide * part.count
        if to.count != size { to = [Float](repeating: 0, count: size) }
        var span = to.mutableSpan, out = span.mutableBytes, at = 0
        for x in Swift.stride(from: 0, to: columns, by: wide) {
            let some = min(wide, columns - x)
            for z in part {
                let from = numbers.extracting(droppingFirst: (z * stride + x) * 4)
                var i = 0
                while i + 8 <= some { out.storeBytes(of: from.load(fromByteOffset: i * 4, as: SIMD8<Float>.self), toByteOffset: (at + i) * 4, as: SIMD8<Float>.self); i += 8 }
                while i < wide { out.storeBytes(of: i < some ? from.load(fromByteOffset: i * 4, as: Float.self) : 0, toByteOffset: (at + i) * 4, as: Float.self); i += 1 }
                at += wide
            }
        }
    }

    /// Packs `a` column panels (`high` floats per step) via 4×4 NEON in-register transpose.
    fileprivate func stand(_ to: inout [Float], _ part: Range<Int>, _ along: Range<Int>, _ high: Int) {
        let size = (part.count + high - 1) / high * high * along.count
        if to.count != size { to = [Float](repeating: 0, count: size) }
        var span = to.mutableSpan, out = span.mutableBytes
        for top in Swift.stride(from: 0, to: part.count, by: high) {
            var y = 0
            while y + 4 <= min(high, part.count - top) {
                let row = (part.lowerBound + top + y) * stride
                func at(_ r: Int, _ x: Int) -> SIMD4<Float> { numbers.load(fromByteOffset: (row + r * stride + x) * 4, as: SIMD4<Float>.self) }
                var x = 0
                while x + 4 <= along.count {
                    let a = at(0, along.lowerBound + x), b = at(1, along.lowerBound + x), c = at(2, along.lowerBound + x), d = at(3, along.lowerBound + x)
                    func pair(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> SIMD4<Float> { SIMD4(lowHalf: a, highHalf: b) }
                    let ab = pair(a.evenHalf, b.evenHalf), cd = pair(c.evenHalf, d.evenHalf), ef = pair(a.oddHalf, b.oddHalf), gh = pair(c.oddHalf, d.oddHalf)
                    let all: InlineArray<4, SIMD4<Float>> = [pair(ab.evenHalf, cd.evenHalf), pair(ef.evenHalf, gh.evenHalf), pair(ab.oddHalf, cd.oddHalf), pair(ef.oddHalf, gh.oddHalf)]
                    for i in 0..<4 {
                        out.storeBytes(of: all[i], toByteOffset: ((top * along.count + (x + i) * high) + y) * 4, as: SIMD4<Float>.self)
                    }
                    x += 4
                }
                while x < along.count { for r in 0..<4 { out.storeBytes(of: self[part.lowerBound + top + y + r, along.lowerBound + x], toByteOffset: (top * along.count + x * high + y + r) * 4, as: Float.self) }; x += 1 }
                y += 4
            }
            while y < high {
                for x in 0..<along.count { out.storeBytes(of: top + y < part.count ? self[part.lowerBound + top + y, along.lowerBound + x] : 0, toByteOffset: (top * along.count + x * high + y) * 4, as: Float.self) }
                y += 1
            }
        }
    }
}

private enum Tile32: Equatable {
    case unit(MatrixAccelerator)
    case vectors

    static let few = 12 * 12 * 12
    static let many = 32 * 32 * 32

    var isUnit: Bool { if case .unit = self { true } else { false } }
    // 32x32 for SME2 / SME / AMX / SVE; 8x8 (16 SIMD4<Float> accumulators = 0 register spills!) for NEON!
    var rows: Int { isUnit ? 32 : 8 }
    var columns: Int { isUnit ? 32 : 8 }
    var depth: Int { isUnit ? 512 : 256 }
    var height: Int { isUnit ? 512 : 128 }

    func multiply(_ a: Span<Float>, _ b: Span<Float>, _ sums: inout [Float]) {
        var out = sums.mutableSpan
        if case .unit(let accel) = self {
            if matrix_unit_sums_f32(accel.rawValue, a, b, &out) { return }
            // Rare fallback (e.g., caller owns dormant SME TPIDR2_EL0 state): exact scalar 32x32
            for i in 0..<1024 { out[i] = 0 }
            for k in 0..<a.count / 32 { for r in 0..<32 { for c in 0..<32 { out[r * 32 + c] += a[k * 32 + r] * b[k * 32 + c] } } }
            return
        }
        // Spill-free 8x8 NEON FP32 microkernel: 16 independent SIMD4<Float> accumulators (saturates 4-wide Apple Silicon NEON FMA!)
        let left = a.bytes, right = b.bytes
        var c00 = SIMD4<Float>(), c01 = c00, c10 = c00, c11 = c00
        var c20 = c00, c21 = c00, c30 = c00, c31 = c00
        var c40 = c00, c41 = c00, c50 = c00, c51 = c00
        var c60 = c00, c61 = c00, c70 = c00, c71 = c00
        let steps = a.count / 8
        for k in 0..<steps {
            let b0 = right.load(fromByteOffset: k * 32, as: SIMD4<Float>.self)
            let b1 = right.load(fromByteOffset: k * 32 + 16, as: SIMD4<Float>.self)
            let a0 = left.load(fromByteOffset: k * 32, as: SIMD4<Float>.self)
            let a1 = left.load(fromByteOffset: k * 32 + 16, as: SIMD4<Float>.self)
            c00.addProduct(b0, a0.x); c01.addProduct(b1, a0.x)
            c10.addProduct(b0, a0.y); c11.addProduct(b1, a0.y)
            c20.addProduct(b0, a0.z); c21.addProduct(b1, a0.z)
            c30.addProduct(b0, a0.w); c31.addProduct(b1, a0.w)
            c40.addProduct(b0, a1.x); c41.addProduct(b1, a1.x)
            c50.addProduct(b0, a1.y); c51.addProduct(b1, a1.y)
            c60.addProduct(b0, a1.z); c61.addProduct(b1, a1.z)
            c70.addProduct(b0, a1.w); c71.addProduct(b1, a1.w)
        }
        var bytes = out.mutableBytes
        let all: InlineArray<16, SIMD4<Float>> = [c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51, c60, c61, c70, c71]
        for i in 0..<16 { bytes.storeBytes(of: all[i], toByteOffset: i * 16, as: SIMD4<Float>.self) }
    }
}

// MARK: - Double-Precision (Double) Matrix Product (32x16 AMX / SME / SME2 / SVE + Spill-Free NEON)

extension MutableSpan<Double> {
    /// Adds the product of two double-precision matrices to the numbers here, one row after another.
    ///
    /// Automatically dispatches to 32×16 tiles on Apple AMX (`fma64`), ARM SME/SME2 (`FEAT_SME_F64F64`),
    /// or ARM SVE, falling back to a spill-free 16-accumulator 8×4 NEON FP64 kernel.
    public mutating func add(product a: DoubleMatrixSpan, _ b: DoubleMatrixSpan, stride: Int? = nil, using accelerator: MatrixAccelerator? = nil) {
        let rows = a.rows, columns = b.columns, stride = stride ?? columns
        precondition(a.columns == b.rows, "The left one needs as many columns as the right one has rows")
        precondition(stride >= columns && (rows == 0 || (rows - 1) * stride + columns <= count), "There is no room for the product")
        if rows == 0 || columns == 0 || a.columns == 0 { return }
        let work = rows * columns * a.columns
        if work <= Tile64.few { return addDirectly(a, b, stride) }

        let chosen = accelerator ?? MatrixAccelerator.activeDouble
        let useUnit = chosen != .neon && work >= Tile64.many && (chosen == .amx || chosen == .sve || MatrixAccelerator.activeDouble == chosen)
        let tile = useUnit ? Tile64.unit(chosen) : Tile64.vectors

        var left: [Double] = [], right: [Double] = [], sums = [Double](repeating: 0, count: tile.rows * tile.columns)
        for z in Swift.stride(from: 0, to: a.columns, by: tile.depth) {
            let steps = min(tile.depth, a.columns - z)
            b.lay(&right, z..<z + steps, tile.columns)
            for top in Swift.stride(from: 0, to: rows, by: tile.height) {
                let high = min(tile.height, rows - top)
                a.stand(&left, top..<top + high, z..<z + steps, tile.rows)
                var x = 0
                while x < columns {
                    let side = right.span.extracting(droppingFirst: x * steps).extracting(first: steps * tile.columns)
                    var y = 0
                    while y < high {
                        tile.multiply(left.span.extracting(droppingFirst: y * steps).extracting(first: steps * tile.rows), side, &sums)
                        for r in 0..<min(tile.rows, high - y) {
                            let from = (top + y + r) * stride + x
                            add(sums.span.extracting(droppingFirst: r * tile.columns), to: from..<from + min(tile.columns, columns - x))
                        }
                        y += tile.rows
                    }
                    x += tile.columns
                }
            }
        }
    }

    private mutating func add(_ more: Span<Double>, to place: Range<Int>) {
        var row = _mutatingExtracting(place), out = row.mutableBytes, i = 0
        let more = more.bytes
        while i + 4 <= place.count {
            out.storeBytes(of: out.bytes.load(fromByteOffset: i * 8, as: SIMD4<Double>.self) + more.load(fromByteOffset: i * 8, as: SIMD4<Double>.self), toByteOffset: i * 8, as: SIMD4<Double>.self)
            i += 4
        }
        while i < place.count { out.storeBytes(of: out.bytes.load(fromByteOffset: i * 8, as: Double.self) + more.load(fromByteOffset: i * 8, as: Double.self), toByteOffset: i * 8, as: Double.self); i += 1 }
    }

    private mutating func addDirectly(_ a: DoubleMatrixSpan, _ b: DoubleMatrixSpan, _ stride: Int) {
        for y in 0..<a.rows {
            var row = _mutatingExtracting(y * stride..<y * stride + b.columns), out = row.mutableBytes
            for z in 0..<a.columns {
                let k = a[y, z], from = b.numbers.extracting(droppingFirst: z * b.stride * 8)
                var x = 0
                while x + 4 <= b.columns {
                    let sum = out.bytes.load(fromByteOffset: x * 8, as: SIMD4<Double>.self).addingProduct(from.load(fromByteOffset: x * 8, as: SIMD4<Double>.self), k)
                    out.storeBytes(of: sum, toByteOffset: x * 8, as: SIMD4<Double>.self)
                    x += 4
                }
                if x + 2 <= b.columns {
                    let sum = out.bytes.load(fromByteOffset: x * 8, as: SIMD2<Double>.self).addingProduct(from.load(fromByteOffset: x * 8, as: SIMD2<Double>.self), k)
                    out.storeBytes(of: sum, toByteOffset: x * 8, as: SIMD2<Double>.self)
                    x += 2
                }
                while x < b.columns { out.storeBytes(of: out.bytes.load(fromByteOffset: x * 8, as: Double.self) + k * from.load(fromByteOffset: x * 8, as: Double.self), toByteOffset: x * 8, as: Double.self); x += 1 }
            }
        }
    }
}

extension DoubleMatrixSpan {
    fileprivate func lay(_ to: inout [Double], _ part: Range<Int>, _ wide: Int) {
        let size = (columns + wide - 1) / wide * wide * part.count
        if to.count != size { to = [Double](repeating: 0, count: size) }
        var span = to.mutableSpan, out = span.mutableBytes, at = 0
        for x in Swift.stride(from: 0, to: columns, by: wide) {
            let some = min(wide, columns - x)
            for z in part {
                let from = numbers.extracting(droppingFirst: (z * stride + x) * 8)
                var i = 0
                while i + 4 <= some { out.storeBytes(of: from.load(fromByteOffset: i * 8, as: SIMD4<Double>.self), toByteOffset: (at + i) * 8, as: SIMD4<Double>.self); i += 4 }
                while i < wide { out.storeBytes(of: i < some ? from.load(fromByteOffset: i * 8, as: Double.self) : 0, toByteOffset: (at + i) * 8, as: Double.self); i += 1 }
                at += wide
            }
        }
    }

    fileprivate func stand(_ to: inout [Double], _ part: Range<Int>, _ along: Range<Int>, _ high: Int) {
        let size = (part.count + high - 1) / high * high * along.count
        if to.count != size { to = [Double](repeating: 0, count: size) }
        var span = to.mutableSpan, out = span.mutableBytes
        for top in Swift.stride(from: 0, to: part.count, by: high) {
            var y = 0
            while y + 2 <= min(high, part.count - top) {
                let row = (part.lowerBound + top + y) * stride
                var x = 0
                while x + 2 <= along.count {
                    let r0 = numbers.load(fromByteOffset: (row + along.lowerBound + x) * 8, as: SIMD2<Double>.self)
                    let r1 = numbers.load(fromByteOffset: (row + stride + along.lowerBound + x) * 8, as: SIMD2<Double>.self)
                    out.storeBytes(of: SIMD2<Double>(r0.x, r1.x), toByteOffset: ((top * along.count + x * high) + y) * 8, as: SIMD2<Double>.self)
                    out.storeBytes(of: SIMD2<Double>(r0.y, r1.y), toByteOffset: ((top * along.count + (x + 1) * high) + y) * 8, as: SIMD2<Double>.self)
                    x += 2
                }
                while x < along.count {
                    out.storeBytes(of: self[part.lowerBound + top + y, along.lowerBound + x], toByteOffset: (top * along.count + x * high + y) * 8, as: Double.self)
                    out.storeBytes(of: self[part.lowerBound + top + y + 1, along.lowerBound + x], toByteOffset: (top * along.count + x * high + y + 1) * 8, as: Double.self)
                    x += 1
                }
                y += 2
            }
            while y < high {
                for x in 0..<along.count { out.storeBytes(of: top + y < part.count ? self[part.lowerBound + top + y, along.lowerBound + x] : 0, toByteOffset: (top * along.count + x * high + y) * 8, as: Double.self) }
                y += 1
            }
        }
    }
}

private enum Tile64: Equatable {
    case unit(MatrixAccelerator)
    case vectors

    static let few = 10 * 10 * 10
    static let many = 24 * 24 * 24

    var isUnit: Bool { if case .unit = self { true } else { false } }
    // 32x16 for AMX / SME / SME2 / SVE (all 8 FP64 Z/ZA tiles!); 8x4 (16 SIMD2<Double> accumulators = 0 spills!) for NEON!
    var rows: Int { isUnit ? 32 : 8 }
    var columns: Int { isUnit ? 16 : 4 }
    var depth: Int { isUnit ? 256 : 192 }
    var height: Int { isUnit ? 256 : 128 }

    func multiply(_ a: Span<Double>, _ b: Span<Double>, _ sums: inout [Double]) {
        var out = sums.mutableSpan
        if case .unit(let accel) = self {
            if matrix_unit_sums_f64(accel.rawValue, a, b, &out) { return }
            for i in 0..<512 { out[i] = 0 }
            for k in 0..<a.count / 32 { for r in 0..<32 { for c in 0..<16 { out[r * 16 + c] += a[k * 32 + r] * b[k * 16 + c] } } }
            return
        }
        // Spill-free 8x4 NEON FP64 microkernel: 16 independent SIMD2<Double> accumulators (saturates Apple Silicon NEON FMA!)
        let left = a.bytes, right = b.bytes
        var c00 = SIMD2<Double>(), c01 = c00, c10 = c00, c11 = c00
        var c20 = c00, c21 = c00, c30 = c00, c31 = c00
        var c40 = c00, c41 = c00, c50 = c00, c51 = c00
        var c60 = c00, c61 = c00, c70 = c00, c71 = c00
        let steps = a.count / 8
        for k in 0..<steps {
            let b0 = right.load(fromByteOffset: k * 32, as: SIMD2<Double>.self)
            let b1 = right.load(fromByteOffset: k * 32 + 16, as: SIMD2<Double>.self)
            let a0 = left.load(fromByteOffset: k * 64, as: SIMD2<Double>.self)
            let a1 = left.load(fromByteOffset: k * 64 + 16, as: SIMD2<Double>.self)
            let a2 = left.load(fromByteOffset: k * 64 + 32, as: SIMD2<Double>.self)
            let a3 = left.load(fromByteOffset: k * 64 + 48, as: SIMD2<Double>.self)
            c00.addProduct(b0, a0.x); c01.addProduct(b1, a0.x)
            c10.addProduct(b0, a0.y); c11.addProduct(b1, a0.y)
            c20.addProduct(b0, a1.x); c21.addProduct(b1, a1.x)
            c30.addProduct(b0, a1.y); c31.addProduct(b1, a1.y)
            c40.addProduct(b0, a2.x); c41.addProduct(b1, a2.x)
            c50.addProduct(b0, a2.y); c51.addProduct(b1, a2.y)
            c60.addProduct(b0, a3.x); c61.addProduct(b1, a3.x)
            c70.addProduct(b0, a3.y); c71.addProduct(b1, a3.y)
        }
        var bytes = out.mutableBytes
        let all: InlineArray<16, SIMD2<Double>> = [c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51, c60, c61, c70, c71]
        for i in 0..<16 { bytes.storeBytes(of: all[i], toByteOffset: i * 16, as: SIMD2<Double>.self) }
    }
}

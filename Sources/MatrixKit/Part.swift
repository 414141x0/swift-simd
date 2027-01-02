// MatrixKit/Part.swift
// Where things are: parts of matrices, and memory to work in.

import CMatrix

/// A rectangle of a matrix, as places in the memory of the whole. So a part can change another one, and nothing has to be copied.
struct Part {
    /// Where its first number is.
    var at: Int
    var rows: Int, columns: Int
    /// From one row to the next.
    let stride: Int

    @inline(__always) init(at: Int = 0, rows: Int, columns: Int, stride: Int) { self.at = at; self.rows = rows; self.columns = columns; self.stride = stride }
    /// A part of this part.
    @inline(__always) subscript(_ r: Range<Int>, _ c: Range<Int>) -> Part { Part(at: at + r.lowerBound * stride + c.lowerBound, rows: r.count, columns: c.count, stride: stride) }
    /// Where one number is.
    @inline(__always) subscript(_ r: Int, _ c: Int) -> Int { at + r * stride + c }
    /// Where the numbers of a row are.
    @inline(__always) func row(_ r: Int) -> Range<Int> { let from = at + r * stride; return from..<from + columns }
    var isEmpty: Bool { rows == 0 || columns == 0 }
    /// A square part whose diagonal is a part of the one of the whole.
    @inline(__always) subscript(both r: Range<Int>) -> Part { self[r, r] }
}

/// Memory to work in. It begins where a line of the cache does, and is there once for everything that needs it in turn.
struct Room<Element: MatrixElement>: Sendable {
    private var numbers: [Element]
    private var start: Int
    private(set) var count: Int

    private init() { (numbers, start, count) = ([], 0, 0) }
    init(_ count: Int) {
        let size = MemoryLayout<Element>.stride, all = [Element](repeating: 0, count: count == 0 ? 0 : count + 128 / size)
        start = count == 0 ? 0 : matrix_to_line(all.span.bytes) / size
        numbers = all
        self.count = count
    }
    /// Hands the memory over. Two parts of one value can't be changed at the same time, but two values can: so whoever needs several rooms takes them out first, and puts them back in the end. Nothing is copied.
    mutating func taken() -> Room {
        var other = Room()
        swap(&other, &self)
        return other
    }
    var span: Span<Element> { @_lifetime(borrow self) get { numbers.span.extracting(start..<start + count) } }
    var mutableSpan: MutableSpan<Element> { @_lifetime(&self) mutating get { numbers.mutableSpan._consumingExtracting(start..<start + count) } }

    /// How far apart rows should be. If that is a multiple of 256 bytes, what is above each other in a column is in the same bank of the cache, and comes one after the other.
    static func stride(_ columns: Int) -> Int {
        let half = 128 / MemoryLayout<Element>.stride, lines = (columns + half - 1) / half
        return columns <= 2 * half ? lines * half : (lines | 1) * half
    }
}

/// How a product gets to where it belongs.
struct Way: OptionSet {
    let rawValue: UInt8
    /// It takes the place of what is there, and isn't added to it.
    static let fresh = Way(rawValue: 1)
    /// It is taken away.
    static let minus = Way(rawValue: 2)
    /// Only what is on the diagonal or above it matters. The rest may be anything afterwards.
    static let upper = Way(rawValue: 4)
}

extension matrix_work {
    init(_ rows: Int, _ columns: Int, steps: Int, left: (step: Int, group: Int), right: (step: Int, group: Int) = (0, 0), stride: Int = 0, _ way: Way = []) {
        self.init(rows: rows, columns: columns, steps: steps, left_step: left.step, left_group: left.group, right_step: right.step, right_group: right.group, stride: stride,
                  is_fresh: way.contains(.fresh), is_upper: way.contains(.upper), is_minus: way.contains(.minus))
    }
}

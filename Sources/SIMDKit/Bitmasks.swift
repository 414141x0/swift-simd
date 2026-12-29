// Bitmasks.swift — Minimal intra-vector parallel prefix scans (non-redundant with Scanning.swift).

extension SIMD4<UInt32> {
    /// Inclusive parallel prefix sum across all four lanes (`[a, a+b, a+b+c, a+b+c+d]`) in two vector steps.
    @inlinable @inline(__always)
    public func inclusivePrefixSum() -> Self {
        let s1 = self &+ Self(0, self[0], self[1], self[2])
        return s1 &+ Self(0, 0, s1[0], s1[1])
    }

    /// Exclusive parallel prefix sum across all four lanes (`[0, a, a+b, a+b+c]`).
    @inlinable @inline(__always)
    public func exclusivePrefixSum() -> Self {
        let inc = inclusivePrefixSum()
        return Self(0, inc[0], inc[1], inc[2])
    }
}

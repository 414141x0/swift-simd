#!/bin/zsh
# Builds and runs a pure Embedded Swift verification & live hardware benchmark for MatrixKit
# (AMX / SME / SME2 / SVE / NEON + Parallel Hybrid GEMM) on macOS AND audits iOS (arm64-apple-ios27.0).
set -euo pipefail

root=${0:A:h:h}
ws=${root:h}
tc_root=${SWIFT_TOOLCHAIN:-$HOME/Library/Developer/Toolchains/swift-DEVELOPMENT-SNAPSHOT-2026-08-21-a.xctoolchain/usr}
swiftc=$tc_root/bin/swiftc
clang=$tc_root/bin/clang
ld=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld
mac_sdk=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
ios_sdk=/Applications/Xcode.app/Contents/Developer/Platforms/iPhoneOS.platform/Developer/SDKs/iPhoneOS.sdk

out=$root/.build/embedded-matrix-bench
rm -rf "$out"
mkdir -p "$out/macos" "$out/ios" "$out/cexecutors"

# 1. Pure Embedded Swift audit on macOS & iOS
for target in macos ios; do
    if [[ "$target" == "macos" ]]; then
        sdk=$mac_sdk; triple=arm64-apple-macosx27.0; cpu_flags=()
    else
        sdk=$ios_sdk; triple=arm64-apple-ios27.0; cpu_flags=(-Xcc -mcpu=apple-a15)
    fi
    d=$out/$target
    for m in SIMDKit MatrixKit; do
        $swiftc -O -wmo -parse-as-library -swift-version 6 \
            -enable-experimental-feature Embedded -enable-experimental-feature Lifetimes -enable-experimental-feature SafeInteropWrappers \
            -strict-memory-safety -warnings-as-errors -target $triple -sdk $sdk "${cpu_flags[@]}" \
            -I "$root/Sources/CMatrix" -module-name $m \
            -emit-module -emit-module-path "$d/$m.swiftmodule" -emit-object -o "$d/$m.o" "$root/Sources/$m"/*.swift
        print "$m ($target): ok ($(stat -f %z "$d/$m.o") bytes)"
    done
done

# 2. Build Parallel + Executors (macOS Embedded Swift) for Hybrid AMX/SME + NEON live benchmark
$swiftc -O -wmo -parse-as-library -swift-version 6 \
    -enable-experimental-feature Embedded -enable-experimental-feature Lifetimes -enable-experimental-feature SafeInteropWrappers \
    -strict-memory-safety -warnings-as-errors -target arm64-apple-macosx27.0 -sdk $mac_sdk \
    -I "$ws/swift-parallel/Sources/CParallel" -module-name Parallel \
    -emit-module -emit-module-path "$out/macos/Parallel.swiftmodule" -emit-object -o "$out/macos/Parallel.o" \
    "$ws/swift-parallel/Sources/Parallel"/*.swift

cp "$ws/swift-executors/Sources/CExecutors/include/cexecutors.h" "$out/cexecutors/"
cat > "$out/cexecutors/module.modulemap" << 'EOF'
module CExecutors { header "cexecutors.h" export * }
EOF
$clang -O2 -DEXEC_EMBEDDED -arch arm64 -mmacosx-version-min=27.0 -isysroot $mac_sdk \
    -I "$ws/swift-executors/Sources/CExecutors/include" -c "$ws/swift-executors/Sources/CExecutors/platform.c" -o "$out/macos/cexec_platform.o"
$clang -O2 -DEXEC_EMBEDDED -arch arm64 -mmacosx-version-min=27.0 -isysroot $mac_sdk \
    -I "$ws/swift-executors/Sources/CExecutors/include" -c "$ws/swift-executors/Sources/CExecutors/runtime.c" -o "$out/macos/cexec_runtime.o"

$swiftc -O -wmo -parse-as-library -swift-version 6 \
    -enable-experimental-feature Embedded -enable-experimental-feature Lifetimes -enable-experimental-feature SafeInteropWrappers \
    -strict-memory-safety -warnings-as-errors -target arm64-apple-macosx27.0 -sdk $mac_sdk \
    -I "$out/cexecutors" -module-name Executors \
    -emit-module -emit-module-path "$out/macos/Executors.swiftmodule" -emit-object -o "$out/macos/Executors.o" \
    "$ws/swift-executors/Sources/Executors"/*.swift

# 3. Write & run live pure Embedded Swift verification + benchmark harness
cat > "$out/MatrixBench.swift" << 'SWIFT'
import Executors
import MatrixKit
import Parallel
import SIMDKit
import Synchronization
import _Concurrency

private func expect(_ cond: Bool, _ msg: String) {
    if !cond {
        print("FAIL: \(msg)")
        preconditionFailure(msg)
    }
}

private func fmt1(_ v: Double) -> String {
    let tenths = Int((v * 10.0).rounded())
    return "\(tenths / 10).\(abs(tenths % 10))"
}

private func makeF32(_ count: Int, _ seed: Int) -> [Float] {
    var out = [Float](repeating: 0, count: count)
    for i in 0..<count { out[i] = Float(((i &* 7919 &+ seed) % 17) - 8) }
    return out
}

private func makeF64(_ count: Int, _ seed: Int) -> [Double] {
    var out = [Double](repeating: 0, count: count)
    for i in 0..<count { out[i] = Double(((i &* 7919 &+ seed) % 17) - 8) }
    return out
}

private func refF32(_ a: [Float], _ b: [Float], _ m: Int, _ k: Int, _ n: Int) -> [Float] {
    var c = [Float](repeating: 0, count: m * n)
    for y in 0..<m { for z in 0..<k { for x in 0..<n { c[y * n + x] += a[y * k + z] * b[z * n + x] } } }
    return c
}

private func refF64(_ a: [Double], _ b: [Double], _ m: Int, _ k: Int, _ n: Int) -> [Double] {
    var c = [Double](repeating: 0, count: m * n)
    for y in 0..<m { for z in 0..<k { for x in 0..<n { c[y * n + x] += a[y * k + z] * b[z * n + x] } } }
    return c
}

private func verifyCorrectness() {
    print("=== MatrixKit Pure Embedded Swift Hardware Verification ===")
    print("Active FP32 Accelerator: \(MatrixAccelerator.active.name) | FP64: \(MatrixAccelerator.activeDouble.name) | VectorWidth: \(MatrixAccelerator.vectorBytes) B")
    print("CPU Topology: \(Parallel.fastCores) fast / \(Parallel.cores) total cores (\(Parallel.performanceLevels) perf levels)")

    // FP32 bit-exactness across edge sizes (hitting direct, NEON 8x8, and AMX/SME 32x32!)
    let sizes32: [(Int, Int, Int)] = [(1, 1, 1), (7, 9, 31), (31, 33, 32), (32, 1, 1024), (32, 65, 32), (65, 129, 67), (100, 100, 100)]
    for (m, k, n) in sizes32 {
        let a = makeF32(m * k, 3), b = makeF32(k * n, 11)
        let ref = refF32(a, b, m, k, n)

        var cAuto = [Float](repeating: 0, count: m * n)
        do { var out = cAuto.mutableSpan; out.add(product: MatrixSpan(a.span, rows: m, columns: k), MatrixSpan(b.span, rows: k, columns: n)) }
        expect(cAuto == ref, "FP32 auto (\(MatrixAccelerator.active.name)) exact for \(m)x\(k)x\(n)")

        var cNeon = [Float](repeating: 0, count: m * n)
        do { var out = cNeon.mutableSpan; out.add(product: MatrixSpan(a.span, rows: m, columns: k), MatrixSpan(b.span, rows: k, columns: n), using: .neon) }
        expect(cNeon == ref, "FP32 NEON exact for \(m)x\(k)x\(n)")
    }
    print("PASS: FP32 (\(MatrixAccelerator.active.name) + NEON) 100% bit-exact across all edge sizes!")

    // FP64 bit-exactness across edge sizes (hitting direct, NEON 8x4, and AMX/SME 32x16!)
    let sizes64: [(Int, Int, Int)] = [(1, 1, 1), (7, 9, 15), (31, 33, 17), (32, 1, 512), (32, 65, 16), (65, 97, 35), (96, 80, 64)]
    for (m, k, n) in sizes64 {
        let a = makeF64(m * k, 5), b = makeF64(k * n, 13)
        let ref = refF64(a, b, m, k, n)

        var cAuto = [Double](repeating: 0, count: m * n)
        do { var out = cAuto.mutableSpan; out.add(product: DoubleMatrixSpan(a.span, rows: m, columns: k), DoubleMatrixSpan(b.span, rows: k, columns: n)) }
        expect(cAuto == ref, "FP64 auto (\(MatrixAccelerator.activeDouble.name)) exact for \(m)x\(k)x\(n)")

        var cNeon = [Double](repeating: 0, count: m * n)
        do { var out = cNeon.mutableSpan; out.add(product: DoubleMatrixSpan(a.span, rows: m, columns: k), DoubleMatrixSpan(b.span, rows: k, columns: n), using: .neon) }
        expect(cNeon == ref, "FP64 NEON exact for \(m)x\(k)x\(n)")
    }
    print("PASS: FP64 (\(MatrixAccelerator.activeDouble.name) + NEON) 100% bit-exact across all edge sizes!")
}

private func runParallelAndBenchmarks() async {
    // 1. Concurrent thread-safety stress test (32 simultaneous tasks hitting AMX/SME!)
    let sa = makeF32(128 * 128, 3), sb = makeF32(128 * 128, 11)
    let sRef = refF32(sa, sb, 128, 128, 128)
    let okCount = await (0..<32).concurrentReduce(into: 0, workers: Parallel.cores, { acc, _ in
        var c = [Float](repeating: 0, count: 128 * 128)
        do { var out = c.mutableSpan; out.add(product: MatrixSpan(sa.span, rows: 128, columns: 128), MatrixSpan(sb.span, rows: 128, columns: 128)) }
        if c == sRef { acc &+= 1 }
    }, combine: { $0 &+= $1 })
    expect(okCount == 32, "32 concurrent tasks hitting \(MatrixAccelerator.active.name) bit-exact")
    print("PASS: 32 concurrent tasks hitting \(MatrixAccelerator.active.name) simultaneously: 100% bit-exact!")

    // 2. Live 512x512x512 & 1024x1024x1024 FP32 & FP64 Throughput Benchmarks!
    let n32 = 1024
    let a32 = makeF32(n32 * n32, 3), b32 = makeF32(n32 * n32, 7)
    let flops32 = 2.0 * Double(n32) * Double(n32) * Double(n32)

    // 2a. Single-core NEON FP32
    var c32 = [Float](repeating: 0, count: n32 * n32)
    do { var out = c32.mutableSpan; out.add(product: MatrixSpan(a32.span, rows: n32, columns: n32), MatrixSpan(b32.span, rows: n32, columns: n32), using: .neon) }
    c32 = [Float](repeating: 0, count: n32 * n32)
    let tN32_0 = Executors.monotonicNanoseconds
    do { var out = c32.mutableSpan; out.add(product: MatrixSpan(a32.span, rows: n32, columns: n32), MatrixSpan(b32.span, rows: n32, columns: n32), using: .neon) }
    let neon32Gflops = flops32 / Double(Executors.monotonicNanoseconds &- tN32_0)

    // 2b. Single-core Matrix Unit (AMX/SME2) FP32
    var c32Unit = [Float](repeating: 0, count: n32 * n32)
    do { var out = c32Unit.mutableSpan; out.add(product: MatrixSpan(a32.span, rows: n32, columns: n32), MatrixSpan(b32.span, rows: n32, columns: n32)) }
    c32Unit = [Float](repeating: 0, count: n32 * n32)
    let tU32_0 = Executors.monotonicNanoseconds
    do { var out = c32Unit.mutableSpan; out.add(product: MatrixSpan(a32.span, rows: n32, columns: n32), MatrixSpan(b32.span, rows: n32, columns: n32)) }
    let unit32Gflops = flops32 / Double(Executors.monotonicNanoseconds &- tU32_0)
    expect(c32Unit == c32, "FP32 1024^3 1-core \(MatrixAccelerator.active.name) bit-exact with NEON!")

    // 2c. Parallel Hybrid (Proportionally-scheduled AMX/SME on fast cluster + P-core NEON via Parallel!)
    // Apply Apple-M5-SME-Research's key finding: give AMX large row blocks (~75%) and sibling P-cores NEON (~25%)
    // so both units finish simultaneously with ZERO slow E-core tail stalls!
    var c32Par = [Float](repeating: 0, count: n32 * n32)
    let splitRow32 = 768 // 768 rows AMX (1 worker) + 256 rows NEON (3 P-core workers) = balanced M1 P-cluster!
    let tP32_0 = Executors.monotonicNanoseconds
    do {
        var out = c32Par.mutableSpan
        await out.concurrentForEach(partsOf: 64 * n32, workers: Parallel.fastCores) { place, slice in
            let r0 = place.lowerBound / n32
            let r1 = place.upperBound / n32
            let accel: MatrixAccelerator = r0 < splitRow32 ? MatrixAccelerator.active : .neon
            slice.add(product: MatrixSpan(a32.span, rows: n32, columns: n32).rows(r0..<r1), MatrixSpan(b32.span, rows: n32, columns: n32), using: accel)
        }
    }
    let par32Gflops = flops32 / Double(Executors.monotonicNanoseconds &- tP32_0)
    expect(c32Par == c32Unit, "Parallel Hybrid FP32 1024^3 bit-exact with single-core \(MatrixAccelerator.active.name)!")

    // 2d. Multi-Cluster Parallel AMX/SME (2 workers driving P-cluster + E-cluster AMX/SME units simultaneously!)
    var c32MultiUnit = [Float](repeating: 0, count: n32 * n32)
    let tMU32_0 = Executors.monotonicNanoseconds
    do {
        var out = c32MultiUnit.mutableSpan
        await out.concurrentForEach(partsOf: 128 * n32, workers: Parallel.fastCores) { place, slice in
            let r0 = place.lowerBound / n32
            let r1 = place.upperBound / n32
            slice.add(product: MatrixSpan(a32.span, rows: n32, columns: n32).rows(r0..<r1), MatrixSpan(b32.span, rows: n32, columns: n32))
        }
    }
    let multiUnit32Gflops = flops32 / Double(Executors.monotonicNanoseconds &- tMU32_0)
    expect(c32MultiUnit == c32Unit, "Multi-Core FP32 1024^3 bit-exact!")

    // 3. Live 1024x1024x1024 FP64 DGEMM Benchmarks!
    let n64 = 1024
    let a64 = makeF64(n64 * n64, 5), b64 = makeF64(n64 * n64, 9)
    let flops64 = 2.0 * Double(n64) * Double(n64) * Double(n64)

    var c64 = [Double](repeating: 0, count: n64 * n64)
    do { var out = c64.mutableSpan; out.add(product: DoubleMatrixSpan(a64.span, rows: n64, columns: n64), DoubleMatrixSpan(b64.span, rows: n64, columns: n64), using: .neon) }
    c64 = [Double](repeating: 0, count: n64 * n64)
    let tN64_0 = Executors.monotonicNanoseconds
    do { var out = c64.mutableSpan; out.add(product: DoubleMatrixSpan(a64.span, rows: n64, columns: n64), DoubleMatrixSpan(b64.span, rows: n64, columns: n64), using: .neon) }
    let neon64Gflops = flops64 / Double(Executors.monotonicNanoseconds &- tN64_0)

    var c64Unit = [Double](repeating: 0, count: n64 * n64)
    do { var out = c64Unit.mutableSpan; out.add(product: DoubleMatrixSpan(a64.span, rows: n64, columns: n64), DoubleMatrixSpan(b64.span, rows: n64, columns: n64)) }
    c64Unit = [Double](repeating: 0, count: n64 * n64)
    let tU64_0 = Executors.monotonicNanoseconds
    do { var out = c64Unit.mutableSpan; out.add(product: DoubleMatrixSpan(a64.span, rows: n64, columns: n64), DoubleMatrixSpan(b64.span, rows: n64, columns: n64)) }
    let unit64Gflops = flops64 / Double(Executors.monotonicNanoseconds &- tU64_0)
    expect(c64Unit == c64, "FP64 1024^3 1-core \(MatrixAccelerator.activeDouble.name) bit-exact with NEON!")

    var c64Par = [Double](repeating: 0, count: n64 * n64)
    let splitRow64 = 704 // Balanced P-cluster AMX + 3 P-core NEON FP64!
    let tP64_0 = Executors.monotonicNanoseconds
    do {
        var out = c64Par.mutableSpan
        await out.concurrentForEach(partsOf: 64 * n64, workers: Parallel.fastCores) { place, slice in
            let r0 = place.lowerBound / n64
            let r1 = place.upperBound / n64
            let accel: MatrixAccelerator = r0 < splitRow64 ? MatrixAccelerator.activeDouble : .neon
            slice.add(product: DoubleMatrixSpan(a64.span, rows: n64, columns: n64).rows(r0..<r1), DoubleMatrixSpan(b64.span, rows: n64, columns: n64), using: accel)
        }
    }
    let par64Gflops = flops64 / Double(Executors.monotonicNanoseconds &- tP64_0)
    expect(c64Par == c64Unit, "Parallel Hybrid FP64 1024^3 bit-exact with single-core \(MatrixAccelerator.activeDouble.name)!")

    var c64MultiUnit = [Double](repeating: 0, count: n64 * n64)
    let tMU64_0 = Executors.monotonicNanoseconds
    do {
        var out = c64MultiUnit.mutableSpan
        await out.concurrentForEach(partsOf: 128 * n64, workers: Parallel.fastCores) { place, slice in
            let r0 = place.lowerBound / n64
            let r1 = place.upperBound / n64
            slice.add(product: DoubleMatrixSpan(a64.span, rows: n64, columns: n64).rows(r0..<r1), DoubleMatrixSpan(b64.span, rows: n64, columns: n64))
        }
    }
    let multiUnit64Gflops = flops64 / Double(Executors.monotonicNanoseconds &- tMU64_0)
    expect(c64MultiUnit == c64Unit, "Parallel FP64 1024^3 bit-exact!")

    print("BENCH [1024^3 Pure Embedded Swift on Live Hardware]:")
    print("  FP32 1-Core NEON (8x8):              \(fmt1(neon32Gflops)) GFLOP/s")
    print("  FP32 1-Core \(MatrixAccelerator.active.name) (32x32):            \(fmt1(unit32Gflops)) GFLOP/s (\(fmt1(unit32Gflops / neon32Gflops))x vs NEON)")
    print("  FP32 Parallel \(MatrixAccelerator.active.name) (\(Parallel.fastCores) fast cores):    \(fmt1(multiUnit32Gflops)) GFLOP/s (\(fmt1(multiUnit32Gflops / neon32Gflops))x vs 1-core NEON)")
    print("  FP32 Hybrid \(MatrixAccelerator.active.name)+NEON (\(Parallel.fastCores) fast cores): \(fmt1(par32Gflops)) GFLOP/s (\(fmt1(par32Gflops / neon32Gflops))x vs 1-core NEON)")
    print("  FP64 1-Core NEON (8x4):              \(fmt1(neon64Gflops)) GFLOP/s")
    print("  FP64 1-Core \(MatrixAccelerator.activeDouble.name) (32x16):            \(fmt1(unit64Gflops)) GFLOP/s (\(fmt1(unit64Gflops / neon64Gflops))x vs NEON)")
    print("  FP64 Parallel \(MatrixAccelerator.activeDouble.name) (\(Parallel.fastCores) fast cores):    \(fmt1(multiUnit64Gflops)) GFLOP/s (\(fmt1(multiUnit64Gflops / neon64Gflops))x vs 1-core NEON)")
    print("  FP64 Hybrid \(MatrixAccelerator.activeDouble.name)+NEON (\(Parallel.fastCores) fast cores): \(fmt1(par64Gflops)) GFLOP/s (\(fmt1(par64Gflops / neon64Gflops))x vs 1-core NEON)")
}

private final class DoneSignal: Sendable {
    let flag = Atomic<Bool>(false)
}

@main struct MatrixBenchRunner {
    static func main() {
        verifyCorrectness()
        let done = DoneSignal()
        Task {
            await runParallelAndBenchmarks()
            done.flag.store(true, ordering: .releasing)
        }
        while !done.flag.load(ordering: .acquiring) {}
        print("=== MATRIXKIT PURE EMBEDDED SWIFT VERIFICATION: ALL PASSED! ===")
    }
}
SWIFT

$swiftc -O -wmo -parse-as-library -swift-version 6 \
    -enable-experimental-feature Embedded -enable-experimental-feature Lifetimes -enable-experimental-feature SafeInteropWrappers \
    -strict-memory-safety -warnings-as-errors -target arm64-apple-macosx27.0 -sdk $mac_sdk \
    -I "$out/macos" -I "$root/Sources/CMatrix" -I "$ws/swift-parallel/Sources/CParallel" -I "$out/cexecutors" \
    -emit-object -o "$out/macos/MatrixBench.o" "$out/MatrixBench.swift"

$clang -target arm64-apple-macos27.0 -isysroot $mac_sdk -fuse-ld="$ld" \
    "$out/macos/MatrixBench.o" "$out/macos/MatrixKit.o" "$out/macos/SIMDKit.o" \
    "$out/macos/Parallel.o" "$out/macos/Executors.o" "$out/macos/cexec_platform.o" "$out/macos/cexec_runtime.o" \
    "$tc_root/lib/swift/embedded/arm64-apple-macos/libswift_Concurrency.a" \
    "$tc_root/lib/swift/embedded/arm64-apple-macos/libswiftEmbeddedPlatformMultiThreadedDarwin.a" \
    "$tc_root/lib/swift/embedded/arm64-apple-macos/libswiftUnicodeDataTables.a" \
    -Wl,-dead_strip -Wl,-dead_strip_dylibs -Wl,-x -Wl,-no_exported_symbols \
    -o "$out/macos/MatrixBench"

"$out/macos/MatrixBench"
print "MatrixBench binary size: $(stat -f %z "$out/macos/MatrixBench") bytes"
print "Exported global symbols: $("$tc_root/bin/llvm-nm" -g --defined-only "$out/macos/MatrixBench" | wc -l | tr -d ' ')"
"$tc_root/bin/llvm-objdump" --macho --dylibs-used "$out/macos/MatrixBench"

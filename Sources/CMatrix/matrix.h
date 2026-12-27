// CMatrix/matrix.h
// The matrix unit of the processor (SME2), which Swift can't reach yet.

#pragma once

#include <lifetimebound.h>
#include <ptrcheck.h>
#include <stdbool.h>
#include <stdint.h>
#if __has_include(<sys/sysctl.h>)
#include <sys/sysctl.h>
#endif

/// Whether there is a matrix unit with vectors of 64 bytes. All that exist in Apple's processors have them.
static inline bool matrix_has_unit(void) {
#if defined(__aarch64__) && defined(__APPLE__)
    int has = 0, wide = 0;
    size_t a = sizeof has, b = sizeof wide;
    return sysctlbyname("hw.optional.arm.FEAT_SME2", &has, &a, 0, 0) == 0 && has && sysctlbyname("hw.optional.arm.sme_max_svl_b", &wide, &b, 0, 0) == 0 && wide == 64;
#else
    return false;
#endif
}

/// Adds up `steps` products of a column of 32 numbers and a row of 32 numbers, and writes the sums, 32 rows of 32.
///
/// It is one block of assembly, from entering the mode of the unit to leaving it, so that nothing else can run in between: outside of
/// that mode the compiler needs to know nothing about it, and no flags. `false` if somebody above still has numbers in the unit.
static inline bool matrix_unit_sums(const float *_Nonnull __counted_by(count) left __noescape, const float *_Nonnull __counted_by(count) right __noescape, long count,
                                    float *_Nonnull __counted_by(room) sums __noescape, long room) {
#if defined(__aarch64__) && defined(__APPLE__)
    if (count < 32 || room < 32 * 32) { return false; }
    uint64_t dormant, steps = (uint64_t)count / 32;
    // TPIDR2_EL0: what a caller wants to be saved before the unit is used.
    __asm__ volatile("mrs %0, S3_3_C13_C0_5" : "=r"(dormant));
    if (dormant) { return false; }
    const float *a = left, *b = right;
    float *c = sums;
    __asm__ volatile(
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p0.s\n"
        "ptrue pn8.s\n"
        "zero {za}\n"
        "1: ld1w {z0.s-z1.s}, pn8/z, [%[a]]\n"
        "ld1w {z2.s-z3.s}, pn8/z, [%[b]]\n"
        "add %[a], %[a], #128\n"
        "add %[b], %[b], #128\n"
        "fmopa za0.s, p0/m, p0/m, z0.s, z2.s\n"
        "fmopa za1.s, p0/m, p0/m, z0.s, z3.s\n"
        "fmopa za2.s, p0/m, p0/m, z1.s, z2.s\n"
        "fmopa za3.s, p0/m, p0/m, z1.s, z3.s\n"
        "subs %[n], %[n], #1\n"
        "b.ne 1b\n"
        "add %[a], %[c], #2048\n"
        "mov w12, #0\n"
        "2: mov z0.s, p0/m, za0h.s[w12, 0]\n"
        "mov z1.s, p0/m, za1h.s[w12, 0]\n"
        "mov z2.s, p0/m, za2h.s[w12, 0]\n"
        "mov z3.s, p0/m, za3h.s[w12, 0]\n"
        "st1w {z0.s-z1.s}, pn8, [%[c]]\n"
        "st1w {z2.s-z3.s}, pn8, [%[a]]\n"
        "add %[c], %[c], #128\n"
        "add %[a], %[a], #128\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.ne 2b\n"
        "smstop\n"
        ".arch_extension nosme2\n"
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [n] "+r"(steps)
        :
        : "memory", "cc", "x12", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
          "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    return true;
#else
    return false;
#endif
}

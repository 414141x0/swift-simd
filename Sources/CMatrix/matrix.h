// CMatrix/matrix.h
// The matrix unit of the processor, which Swift can't reach yet.
//
// Each function is one block of assembly or one leaf, from entering the mode of the unit to leaving it, so that nothing else can run in
// between: outside of that mode the compiler needs to know nothing about it, and no flags.

#pragma once

#include <lifetimebound.h>
#include <ptrcheck.h>
#include <stdbool.h>
#include <stdint.h>
#if __has_include(<sys/sysctl.h>)
#include <sys/sysctl.h>
#endif
#if __has_include(<TargetConditionals.h>)
#include <TargetConditionals.h>
#endif

#if defined(__aarch64__) && defined(__APPLE__)
#define MATRIX_APPLE 1
static inline int matrix_asks(const char *_Nonnull name) {
    int value = 0;
    size_t size = sizeof value;
    void *nothing = NULL;
    return sysctlbyname(name, &value, &size, nothing, 0) == 0 ? value : 0;
}
#endif

/// Whether there is a matrix unit (SME) with vectors of 64 bytes. All that exist in Apple's processors have them.
static inline bool matrix_has_sme(void) {
#ifdef MATRIX_APPLE
    return matrix_asks("hw.optional.arm.FEAT_SME") && matrix_asks("hw.optional.arm.sme_max_svl_b") == 64;
#else
    return false;
#endif
}
/// Whether it can multiply `double` too. That is a part which a processor may leave out.
static inline bool matrix_has_sme_double(void) {
#ifdef MATRIX_APPLE
    return matrix_has_sme() && matrix_asks("hw.optional.arm.FEAT_SME_F64F64");
#else
    return false;
#endif
}
/// Whether there is only the older unit (AMX) of Apple's processors before M4 and A18. In a virtual machine and in the simulator it is out of reach.
static inline bool matrix_has_amx(void) {
#if defined(MATRIX_APPLE) && !TARGET_OS_SIMULATOR
    return !matrix_asks("hw.optional.arm.FEAT_SME") && matrix_asks("hw.optional.arm.FEAT_DotProd") && !matrix_asks("kern.hv_vmm_present");
#else
    return false;
#endif
}

#define MATRIX_ALL_VECTORS "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", \
    "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

#ifdef MATRIX_APPLE
/// TPIDR2_EL0: whether somebody above still has numbers in the unit, which would have to be saved first.
static inline bool matrix_sme_is_taken(void) {
    uint64_t dormant;
    __asm__ volatile("mrs %0, S3_3_C13_C0_5" : "=r"(dormant));
    return dormant != 0;
}
#endif

/// Adds up `steps` products of a column of 32 numbers and a row of 32 numbers, and writes the sums, 32 rows of 32.
/// `false` if the unit is taken.
static inline bool matrix_sme_float(const float *_Nonnull __counted_by(count) left __noescape, const float *_Nonnull __counted_by(count) right __noescape, long count,
                                    float *_Nonnull __counted_by(room) sums __noescape, long room) {
#ifdef MATRIX_APPLE
    if (count < 32 || room < 32 * 32 || matrix_sme_is_taken()) { return false; }
    uint64_t steps = (uint64_t)count / 32;
    // Assembly takes addresses only. How far they go is checked above.
    const float *__unsafe_indexable a = left, *__unsafe_indexable b = right;
    float *__unsafe_indexable c = sums;
    __asm__ volatile(
        ".arch_extension sme\n"
        "smstart\n"
        "ptrue p0.s\n"
        "zero {za}\n"
        "1: ld1w {z0.s}, p0/z, [%[a]]\n"
        "ld1w {z1.s}, p0/z, [%[a], #1, mul vl]\n"
        "ld1w {z2.s}, p0/z, [%[b]]\n"
        "ld1w {z3.s}, p0/z, [%[b], #1, mul vl]\n"
        "add %[a], %[a], #128\n"
        "add %[b], %[b], #128\n"
        "fmopa za0.s, p0/m, p0/m, z0.s, z2.s\n"
        "fmopa za1.s, p0/m, p0/m, z0.s, z3.s\n"
        "fmopa za2.s, p0/m, p0/m, z1.s, z2.s\n"
        "fmopa za3.s, p0/m, p0/m, z1.s, z3.s\n"
        "subs %[n], %[n], #1\n"
        "b.ne 1b\n"
        "add %[a], %[c], #2048\n"
        "mov x13, #16\n"
        "mov w12, #0\n"
        "2: st1w {za0h.s[w12, 0]}, p0, [%[c]]\n"
        "st1w {za1h.s[w12, 0]}, p0, [%[c], x13, lsl #2]\n"
        "st1w {za2h.s[w12, 0]}, p0, [%[a]]\n"
        "st1w {za3h.s[w12, 0]}, p0, [%[a], x13, lsl #2]\n"
        "add %[c], %[c], #128\n"
        "add %[a], %[a], #128\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.ne 2b\n"
        "smstop\n"
        ".arch_extension nosme\n"
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [n] "+r"(steps)
        :
        : "memory", "cc", "x12", "x13", MATRIX_ALL_VECTORS);
    return true;
#else
    return false;
#endif
}

/// The same for `double`: columns of 32 numbers, rows of 16, and 32 rows of 16 sums.
static inline bool matrix_sme_double(const double *_Nonnull __counted_by(count) left __noescape, long count, const double *_Nonnull __counted_by(half) right __noescape, long half,
                                     double *_Nonnull __counted_by(room) sums __noescape, long room) {
#ifdef MATRIX_APPLE
    if (count < 32 || half < count / 32 * 16 || room < 32 * 16 || matrix_sme_is_taken()) { return false; }
    uint64_t steps = (uint64_t)count / 32;
    const double *__unsafe_indexable a = left, *__unsafe_indexable b = right;
    double *__unsafe_indexable c = sums;
    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme-f64f64\n"
        "smstart\n"
        "ptrue p0.d\n"
        "zero {za}\n"
        "1: ld1d {z0.d}, p0/z, [%[a]]\n"
        "ld1d {z1.d}, p0/z, [%[a], #1, mul vl]\n"
        "ld1d {z2.d}, p0/z, [%[a], #2, mul vl]\n"
        "ld1d {z3.d}, p0/z, [%[a], #3, mul vl]\n"
        "ld1d {z4.d}, p0/z, [%[b]]\n"
        "ld1d {z5.d}, p0/z, [%[b], #1, mul vl]\n"
        "add %[a], %[a], #256\n"
        "add %[b], %[b], #128\n"
        "fmopa za0.d, p0/m, p0/m, z0.d, z4.d\n"
        "fmopa za1.d, p0/m, p0/m, z0.d, z5.d\n"
        "fmopa za2.d, p0/m, p0/m, z1.d, z4.d\n"
        "fmopa za3.d, p0/m, p0/m, z1.d, z5.d\n"
        "fmopa za4.d, p0/m, p0/m, z2.d, z4.d\n"
        "fmopa za5.d, p0/m, p0/m, z2.d, z5.d\n"
        "fmopa za6.d, p0/m, p0/m, z3.d, z4.d\n"
        "fmopa za7.d, p0/m, p0/m, z3.d, z5.d\n"
        "subs %[n], %[n], #1\n"
        "b.ne 1b\n"
        "add x14, %[c], #1024\n"
        "add x15, x14, #1024\n"
        "add x16, x15, #1024\n"
        "mov x13, #8\n"
        "mov w12, #0\n"
        "2: st1d {za0h.d[w12, 0]}, p0, [%[c]]\n"
        "st1d {za1h.d[w12, 0]}, p0, [%[c], x13, lsl #3]\n"
        "st1d {za2h.d[w12, 0]}, p0, [x14]\n"
        "st1d {za3h.d[w12, 0]}, p0, [x14, x13, lsl #3]\n"
        "st1d {za4h.d[w12, 0]}, p0, [x15]\n"
        "st1d {za5h.d[w12, 0]}, p0, [x15, x13, lsl #3]\n"
        "st1d {za6h.d[w12, 0]}, p0, [x16]\n"
        "st1d {za7h.d[w12, 0]}, p0, [x16, x13, lsl #3]\n"
        "add %[c], %[c], #128\n"
        "add x14, x14, #128\n"
        "add x15, x15, #128\n"
        "add x16, x16, #128\n"
        "add w12, w12, #1\n"
        "cmp w12, #8\n"
        "b.ne 2b\n"
        "smstop\n"
        ".arch_extension nosme-f64f64\n"
        ".arch_extension nosme\n"
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [n] "+r"(steps)
        :
        : "memory", "cc", "x12", "x13", "x14", "x15", "x16", MATRIX_ALL_VECTORS);
    return true;
#else
    return false;
#endif
}

// MARK: The older unit
// Apple never described AMX. The processors that have it and no SME are all made already, so what is true for them stays true.

#ifdef MATRIX_APPLE
/// The operation is part of the instruction, and so is the number of the register that has the rest.
#define MATRIX_AMX(op, value) __asm__ volatile(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" : : "i"(op), "r"((uint64_t)(value)) : "memory")
#define MATRIX_AMX_MODE(on) __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + %0)" : : "i"(!(on)) : "memory")
enum { matrix_amx_ldx = 0, matrix_amx_ldy = 1, matrix_amx_stz = 5, matrix_amx_fma64 = 10, matrix_amx_fma32 = 12 };
/// Memory, and the register of 64 bytes that is filled from it or written to it.
static inline uint64_t matrix_amx_at(uint64_t reg, const void *_Nonnull p) { return reg << 56 | ((uint64_t)(uintptr_t)p & 0x00FFFFFFFFFFFFFFULL); }
/// Which tile gets the product of which registers.
static inline uint64_t matrix_amx_to(uint64_t tile, uint64_t x, uint64_t y) { return tile << 20 | x * 64 << 10 | y * 64; }
#endif

static inline bool matrix_amx_float(const float *_Nonnull __counted_by(count) left __noescape, const float *_Nonnull __counted_by(count) right __noescape, long count,
                                    float *_Nonnull __counted_by(room) sums __noescape, long room) {
#ifdef MATRIX_APPLE
    if (count < 32 || room < 32 * 32) { return false; }
    const float *a = left, *b = right;
    MATRIX_AMX_MODE(true);
    const long steps = count / 32;
    // The registers of one step, of four sets in turn. The numbers of the next step come while those of this one are multiplied.
#define MATRIX_LOAD(r) if (k < steps) { \
        MATRIX_AMX(matrix_amx_ldy, matrix_amx_at(r, a)); MATRIX_AMX(matrix_amx_ldy, matrix_amx_at(r + 1, a + 16)); \
        MATRIX_AMX(matrix_amx_ldx, matrix_amx_at(r, b)); MATRIX_AMX(matrix_amx_ldx, matrix_amx_at(r + 1, b + 16)); a += 32; b += 32; }
#define MATRIX_STEP(r, next) if (k++ >= steps) { break; } MATRIX_LOAD(next) \
        MATRIX_AMX(matrix_amx_fma32, matrix_amx_to(0, r, r)); MATRIX_AMX(matrix_amx_fma32, matrix_amx_to(1, r + 1, r)); \
        MATRIX_AMX(matrix_amx_fma32, matrix_amx_to(2, r, r + 1)); MATRIX_AMX(matrix_amx_fma32, matrix_amx_to(3, r + 1, r + 1));
    long k = 0;
    MATRIX_LOAD(0)
    while (true) { MATRIX_STEP(0, 2) MATRIX_STEP(2, 4) MATRIX_STEP(4, 6) MATRIX_STEP(6, 0) }
#undef MATRIX_LOAD
#undef MATRIX_STEP
    for (uint64_t row = 0; row < 16; row++) {
        for (uint64_t t = 0; t < 4; t++) { MATRIX_AMX(matrix_amx_stz, matrix_amx_at(row * 4 + t, sums + ((t >> 1) * 16 + row) * 32 + (t & 1) * 16)); }
    }
    MATRIX_AMX_MODE(false);
    return true;
#else
    return false;
#endif
}

static inline bool matrix_amx_double(const double *_Nonnull __counted_by(count) left __noescape, long count, const double *_Nonnull __counted_by(half) right __noescape, long half,
                                     double *_Nonnull __counted_by(room) sums __noescape, long room) {
#ifdef MATRIX_APPLE
    if (count < 32 || half < count / 32 * 16 || room < 32 * 16) { return false; }
    const double *a = left, *b = right;
    MATRIX_AMX_MODE(true);
    const long steps = count / 32;
#define MATRIX_LOAD(x, y) if (k < steps) { \
        MATRIX_AMX(matrix_amx_ldy, matrix_amx_at(y, a)); MATRIX_AMX(matrix_amx_ldy, matrix_amx_at(y + 1, a + 8)); \
        MATRIX_AMX(matrix_amx_ldy, matrix_amx_at(y + 2, a + 16)); MATRIX_AMX(matrix_amx_ldy, matrix_amx_at(y + 3, a + 24)); \
        MATRIX_AMX(matrix_amx_ldx, matrix_amx_at(x, b)); MATRIX_AMX(matrix_amx_ldx, matrix_amx_at(x + 1, b + 8)); a += 32; b += 16; }
#define MATRIX_TWO(t, x, y) MATRIX_AMX(matrix_amx_fma64, matrix_amx_to(t, x, y)); MATRIX_AMX(matrix_amx_fma64, matrix_amx_to(t + 1, x + 1, y));
#define MATRIX_STEP(x, y, nextX, nextY) if (k++ >= steps) { break; } MATRIX_LOAD(nextX, nextY) \
        MATRIX_TWO(0, x, y) MATRIX_TWO(2, x, y + 1) MATRIX_TWO(4, x, y + 2) MATRIX_TWO(6, x, y + 3)
    long k = 0;
    MATRIX_LOAD(0, 0)
    while (true) { MATRIX_STEP(0, 0, 2, 4) MATRIX_STEP(2, 4, 4, 0) MATRIX_STEP(4, 0, 6, 4) MATRIX_STEP(6, 4, 0, 0) }
#undef MATRIX_LOAD
#undef MATRIX_TWO
#undef MATRIX_STEP
    for (uint64_t row = 0; row < 8; row++) {
        for (uint64_t t = 0; t < 8; t++) { MATRIX_AMX(matrix_amx_stz, matrix_amx_at(row * 8 + t, sums + ((t >> 1) * 8 + row) * 16 + (t & 1) * 8)); }
    }
    MATRIX_AMX_MODE(false);
    return true;
#else
    return false;
#endif
}

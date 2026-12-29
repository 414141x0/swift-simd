// CMatrix/matrix.h
// Unified, ABI-safe hardware matrix & scalable vector accelerator backend:
//   - Apple M4/M5+ ARM SME2 (64-byte SVL, 2x software-pipelined 32x32 FP32 & 32x16 FP64)
//   - ARMv9 SME v1          (64-byte SVL, single-vector predicates, 32x32 FP32 & 32x16 FP64)
//   - Apple M1/M2/M3 AMX    (64-byte Z-rows, 2x double-buffered 32x32 FP32 & 32x16 FP64)
//   - ARMv9/Linux SVE       (vector-length-agnostic predicated outer-product kernels)
//   - Fallback              (returns false so MatrixKit runs its spill-free NEON / portable kernel)
//
// Strict ABI discipline:
//   - SME/SME2 blocks isolate `.arch_extension` inside inline asm (never global `-march=+sme`),
//     verify `TPIDR2_EL0 == 0` before `smstart`, and clobber `v0..v31` per XNU `doc/arm/sme.md`.
//   - AMX blocks strictly pair `AMX_SET()` ... `AMX_CLR()` inside a leaf function (non-reentrant ABI),
//     mask pointers to 56 bits (PAC/TBI-safe), and use unaligned-safe 64-byte single-register loads/stores.
//   - All pointers are `ptrcheck` `__counted_by` + `__noescape` so Swift uses `Span` with zero `unsafe`.

#pragma once

#include <lifetimebound.h>
#include <ptrcheck.h>
#include <stdbool.h>
#include <stdint.h>

#if __has_include(<TargetConditionals.h>)
#include <TargetConditionals.h>
#endif
#if __has_include(<sys/sysctl.h>)
#include <sys/sysctl.h>
#endif
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

#if defined(__clang__)
#pragma clang assume_nonnull begin
#endif

/// Hardware matrix / scalable vector accelerator tier (ordered highest -> lowest capability).
enum {
    MATRIX_BACKEND_NEON = 0,
    MATRIX_BACKEND_SVE  = 1,
    MATRIX_BACKEND_AMX  = 2,
    MATRIX_BACKEND_SME  = 3,
    MATRIX_BACKEND_SME2 = 4
};

#if defined(__aarch64__) && defined(__APPLE__)
static inline bool matrix_sysctl_int(const char *name, int *out) {
    size_t sz = sizeof(*out);
    *out = 0;
    return sysctlbyname(name, out, &sz, 0, 0) == 0;
}
#endif

/// Detects the highest-performance hardware matrix/vector backend supported on this CPU.
static inline int32_t matrix_detect_backend(void) {
#if defined(__aarch64__) && defined(__APPLE__)
    int has = 0, wide = 0;
    if (matrix_sysctl_int("hw.optional.arm.FEAT_SME2", &has) && has &&
        matrix_sysctl_int("hw.optional.arm.sme_max_svl_b", &wide) && wide == 64) {
        return MATRIX_BACKEND_SME2;
    }
    if (matrix_sysctl_int("hw.optional.arm.FEAT_SME", &has) && has &&
        matrix_sysctl_int("hw.optional.arm.sme_max_svl_b", &wide) && wide == 64) {
        return MATRIX_BACKEND_SME;
    }
#if !defined(TARGET_OS_SIMULATOR) || !TARGET_OS_SIMULATOR
    // Apple Silicon M1/M2/M3 and A13..A17 all expose Apple AMX (first introduced alongside FEAT_DotProd).
    // Guard against hypervisor VMs (`kern.hv_vmm_present == 1`) where AMX instructions trap.
    int dotprod = 0, vmm = 0;
    if (matrix_sysctl_int("hw.optional.arm.FEAT_DotProd", &dotprod) && dotprod &&
        (!matrix_sysctl_int("kern.hv_vmm_present", &vmm) || vmm == 0)) {
        return MATRIX_BACKEND_AMX;
    }
#endif
    return MATRIX_BACKEND_NEON;
#elif defined(__ARM_FEATURE_SVE)
    return MATRIX_BACKEND_SVE;
#else
    return MATRIX_BACKEND_NEON;
#endif
}

/// Whether the detected hardware backend supports accelerated FP64 (`Double`) matrix tiles.
static inline bool matrix_has_f64_unit(void) {
    int32_t backend = matrix_detect_backend();
    if (backend == MATRIX_BACKEND_AMX || backend == MATRIX_BACKEND_SVE) { return true; }
#if defined(__aarch64__) && defined(__APPLE__)
    if (backend == MATRIX_BACKEND_SME2 || backend == MATRIX_BACKEND_SME) {
        int hasF64 = 0;
        return matrix_sysctl_int("hw.optional.arm.FEAT_SME_F64F64", &hasF64) && hasF64;
    }
#endif
    return false;
}

/// Native hardware vector width in bytes (`64` for AMX / Apple SME, `svcntb()` for SVE, `16` for NEON).
static inline int32_t matrix_svl_bytes(void) {
    int32_t backend = matrix_detect_backend();
    if (backend >= MATRIX_BACKEND_AMX) { return 64; }
#if defined(__ARM_FEATURE_SVE)
    return (int32_t)svcntb();
#else
    return 16;
#endif
}

/// Backward-compatible query: true whenever a dedicated matrix unit (SME2, SME, AMX) or SVE is available.
static inline bool matrix_has_unit(void) {
    return matrix_detect_backend() >= MATRIX_BACKEND_SVE;
}

// MARK: - Apple AMX Inline Encodings (corsix/amx ABI)

#if defined(__aarch64__) && defined(__APPLE__) && (!defined(TARGET_OS_SIMULATOR) || !TARGET_OS_SIMULATOR)

#define MATRIX_AMX_NOP_IMM5(op, imm5) \
    __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (%0 << 5) + %1)" : : "i"(op), "i"(imm5) : "memory")

#define MATRIX_AMX_GPR(op, gpr) \
    __asm__ volatile(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" : : "i"(op), "r"((uint64_t)(gpr)) : "memory")

#define MATRIX_AMX_LDX(gpr)   MATRIX_AMX_GPR(0, gpr)
#define MATRIX_AMX_LDY(gpr)   MATRIX_AMX_GPR(1, gpr)
#define MATRIX_AMX_STZ(gpr)   MATRIX_AMX_GPR(5, gpr)
#define MATRIX_AMX_FMA64(gpr) MATRIX_AMX_GPR(10, gpr)
#define MATRIX_AMX_FMA32(gpr) MATRIX_AMX_GPR(12, gpr)
#define MATRIX_AMX_SET()      MATRIX_AMX_NOP_IMM5(17, 0)
#define MATRIX_AMX_CLR()      MATRIX_AMX_NOP_IMM5(17, 1)

static inline uint64_t matrix_amx_ptr(const void *p) {
    return (uint64_t)(uintptr_t)p & 0x00FFFFFFFFFFFFFFULL;
}

static inline uint64_t matrix_amx_ldst(uint64_t reg, const void *p) {
    return (reg << 56) | matrix_amx_ptr(p);
}

static inline uint64_t matrix_amx_fma(uint64_t z_tile, uint64_t x_byte_off, uint64_t y_byte_off) {
    return (z_tile << 20) | (x_byte_off << 10) | y_byte_off;
}

/// 2x double-buffered Apple AMX 32x32 FP32 outer-product microkernel (all 4 16x16 Z tiles simultaneously).
/// Uses a single register-resident loop with zero intermediate memory clobbers and automatic 128-byte pair loads.
static inline bool matrix_amx_sums_f32(const float *left, const float *right, uint64_t steps, float *sums) {
    // Precompute all 8 FMA32 control words into registers before entering AMX loop.
    const uint64_t f00 = matrix_amx_fma(0,   0,   0), f01 = matrix_amx_fma(1,  64,   0);
    const uint64_t f02 = matrix_amx_fma(2,   0,  64), f03 = matrix_amx_fma(3,  64,  64);
    const uint64_t f10 = matrix_amx_fma(0, 128, 128), f11 = matrix_amx_fma(1, 192, 128);
    const uint64_t f12 = matrix_amx_fma(2, 128, 192), f13 = matrix_amx_fma(3, 192, 192);

    // Bank-indexed address registers: keep base pointer masked to 56 bits and increment by 128 B/step.
    uint64_t a0 = matrix_amx_ldst(0, left), a1 = matrix_amx_ldst(1, left + 16);
    uint64_t b0 = matrix_amx_ldst(0, right), b1 = matrix_amx_ldst(1, right + 16);
    const uint64_t bank2 = 2ULL << 56;
    const uint64_t pairBit = 1ULL << 62;
    const bool aAligned = (((uintptr_t)left) & 127ULL) == 0;
    const bool bAligned = (((uintptr_t)right) & 127ULL) == 0;

    MATRIX_AMX_SET();

    uint64_t k = 0;
    if (steps >= 2) {
        if (aAligned) { MATRIX_AMX_LDY(pairBit | a0); } else { MATRIX_AMX_LDY(a0); MATRIX_AMX_LDY(a1); }
        if (bAligned) { MATRIX_AMX_LDX(pairBit | b0); } else { MATRIX_AMX_LDX(b0); MATRIX_AMX_LDX(b1); }
        a0 += 128; a1 += 128; b0 += 128; b1 += 128;

        for (; k + 2 <= steps; k += 2) {
            if (aAligned) { MATRIX_AMX_LDY(pairBit | (a0 + bank2)); } else { MATRIX_AMX_LDY(a0 + bank2); MATRIX_AMX_LDY(a1 + bank2); }
            MATRIX_AMX_FMA32(f00); MATRIX_AMX_FMA32(f01);
            if (bAligned) { MATRIX_AMX_LDX(pairBit | (b0 + bank2)); } else { MATRIX_AMX_LDX(b0 + bank2); MATRIX_AMX_LDX(b1 + bank2); }
            MATRIX_AMX_FMA32(f02); MATRIX_AMX_FMA32(f03);
            a0 += 128; a1 += 128; b0 += 128; b1 += 128;

            if (k + 2 < steps) {
                if (aAligned) { MATRIX_AMX_LDY(pairBit | a0); } else { MATRIX_AMX_LDY(a0); MATRIX_AMX_LDY(a1); }
                MATRIX_AMX_FMA32(f10); MATRIX_AMX_FMA32(f11);
                if (bAligned) { MATRIX_AMX_LDX(pairBit | b0); } else { MATRIX_AMX_LDX(b0); MATRIX_AMX_LDX(b1); }
                MATRIX_AMX_FMA32(f12); MATRIX_AMX_FMA32(f13);
                a0 += 128; a1 += 128; b0 += 128; b1 += 128;
            } else {
                MATRIX_AMX_FMA32(f10); MATRIX_AMX_FMA32(f11);
                MATRIX_AMX_FMA32(f12); MATRIX_AMX_FMA32(f13);
            }
        }
        if (k < steps) {
            MATRIX_AMX_FMA32(f00); MATRIX_AMX_FMA32(f01);
            MATRIX_AMX_FMA32(f02); MATRIX_AMX_FMA32(f03);
        }
    } else if (steps == 1) {
        MATRIX_AMX_LDY(a0); MATRIX_AMX_LDY(a1);
        MATRIX_AMX_LDX(b0); MATRIX_AMX_LDX(b1);
        MATRIX_AMX_FMA32(f00); MATRIX_AMX_FMA32(f01);
        MATRIX_AMX_FMA32(f02); MATRIX_AMX_FMA32(f03);
    }

    // Store all 64 Z rows -> 32x32 row-major `sums`
    uint64_t s0 = matrix_amx_ldst(0, sums), s1 = matrix_amx_ldst(1, sums + 16);
    uint64_t s2 = matrix_amx_ldst(2, sums + 512), s3 = matrix_amx_ldst(3, sums + 528);
    const uint64_t rowStep = (4ULL << 56) | 128ULL;
    for (uint64_t j = 0; j < 16; j++) {
        MATRIX_AMX_STZ(s0); MATRIX_AMX_STZ(s1);
        MATRIX_AMX_STZ(s2); MATRIX_AMX_STZ(s3);
        s0 += rowStep; s1 += rowStep; s2 += rowStep; s3 += rowStep;
    }

    MATRIX_AMX_CLR();
    return true;
}

/// 2x double-buffered Apple AMX 32x16 FP64 outer-product microkernel (all 8 8x8 Z tiles simultaneously!).
/// `left`: `steps * 32` doubles (A column panels); `right`: `steps * 16` doubles (B row panels); `sums`: 32x16 doubles.
static inline bool matrix_amx_sums_f64(const double *left, const double *right, uint64_t steps, double *sums) {
    MATRIX_AMX_SET();

    uint64_t k = 0;
    if (steps >= 2) {
        MATRIX_AMX_LDY(matrix_amx_ldst(0, left));
        MATRIX_AMX_LDY(matrix_amx_ldst(1, left + 8));
        MATRIX_AMX_LDY(matrix_amx_ldst(2, left + 16));
        MATRIX_AMX_LDY(matrix_amx_ldst(3, left + 24));
        MATRIX_AMX_LDX(matrix_amx_ldst(0, right));
        MATRIX_AMX_LDX(matrix_amx_ldst(1, right + 8));
        left += 32;
        right += 16;

        for (; k + 2 <= steps; k += 2) {
            MATRIX_AMX_LDY(matrix_amx_ldst(4, left));
            MATRIX_AMX_LDY(matrix_amx_ldst(5, left + 8));
            MATRIX_AMX_FMA64(matrix_amx_fma(0, 0,   0));
            MATRIX_AMX_FMA64(matrix_amx_fma(1, 64,  0));
            MATRIX_AMX_FMA64(matrix_amx_fma(2, 0,  64));
            MATRIX_AMX_FMA64(matrix_amx_fma(3, 64, 64));
            MATRIX_AMX_LDY(matrix_amx_ldst(6, left + 16));
            MATRIX_AMX_LDY(matrix_amx_ldst(7, left + 24));
            MATRIX_AMX_LDX(matrix_amx_ldst(2, right));
            MATRIX_AMX_LDX(matrix_amx_ldst(3, right + 8));
            MATRIX_AMX_FMA64(matrix_amx_fma(4, 0,  128));
            MATRIX_AMX_FMA64(matrix_amx_fma(5, 64, 128));
            MATRIX_AMX_FMA64(matrix_amx_fma(6, 0,  192));
            MATRIX_AMX_FMA64(matrix_amx_fma(7, 64, 192));
            left += 32;
            right += 16;

            if (k + 2 < steps) {
                MATRIX_AMX_LDY(matrix_amx_ldst(0, left));
                MATRIX_AMX_LDY(matrix_amx_ldst(1, left + 8));
                MATRIX_AMX_FMA64(matrix_amx_fma(0, 128, 256));
                MATRIX_AMX_FMA64(matrix_amx_fma(1, 192, 256));
                MATRIX_AMX_FMA64(matrix_amx_fma(2, 128, 320));
                MATRIX_AMX_FMA64(matrix_amx_fma(3, 192, 320));
                MATRIX_AMX_LDY(matrix_amx_ldst(2, left + 16));
                MATRIX_AMX_LDY(matrix_amx_ldst(3, left + 24));
                MATRIX_AMX_LDX(matrix_amx_ldst(0, right));
                MATRIX_AMX_LDX(matrix_amx_ldst(1, right + 8));
                MATRIX_AMX_FMA64(matrix_amx_fma(4, 128, 384));
                MATRIX_AMX_FMA64(matrix_amx_fma(5, 192, 384));
                MATRIX_AMX_FMA64(matrix_amx_fma(6, 128, 448));
                MATRIX_AMX_FMA64(matrix_amx_fma(7, 192, 448));
                left += 32;
                right += 16;
            } else {
                MATRIX_AMX_FMA64(matrix_amx_fma(0, 128, 256));
                MATRIX_AMX_FMA64(matrix_amx_fma(1, 192, 256));
                MATRIX_AMX_FMA64(matrix_amx_fma(2, 128, 320));
                MATRIX_AMX_FMA64(matrix_amx_fma(3, 192, 320));
                MATRIX_AMX_FMA64(matrix_amx_fma(4, 128, 384));
                MATRIX_AMX_FMA64(matrix_amx_fma(5, 192, 384));
                MATRIX_AMX_FMA64(matrix_amx_fma(6, 128, 448));
                MATRIX_AMX_FMA64(matrix_amx_fma(7, 192, 448));
            }
        }
        if (k < steps) {
            MATRIX_AMX_FMA64(matrix_amx_fma(0, 0,   0));
            MATRIX_AMX_FMA64(matrix_amx_fma(1, 64,  0));
            MATRIX_AMX_FMA64(matrix_amx_fma(2, 0,  64));
            MATRIX_AMX_FMA64(matrix_amx_fma(3, 64, 64));
            MATRIX_AMX_FMA64(matrix_amx_fma(4, 0,  128));
            MATRIX_AMX_FMA64(matrix_amx_fma(5, 64, 128));
            MATRIX_AMX_FMA64(matrix_amx_fma(6, 0,  192));
            MATRIX_AMX_FMA64(matrix_amx_fma(7, 64, 192));
        }
    } else if (steps == 1) {
        MATRIX_AMX_LDY(matrix_amx_ldst(0, left));
        MATRIX_AMX_LDY(matrix_amx_ldst(1, left + 8));
        MATRIX_AMX_LDY(matrix_amx_ldst(2, left + 16));
        MATRIX_AMX_LDY(matrix_amx_ldst(3, left + 24));
        MATRIX_AMX_LDX(matrix_amx_ldst(0, right));
        MATRIX_AMX_LDX(matrix_amx_ldst(1, right + 8));
        MATRIX_AMX_FMA64(matrix_amx_fma(0, 0,   0));
        MATRIX_AMX_FMA64(matrix_amx_fma(1, 64,  0));
        MATRIX_AMX_FMA64(matrix_amx_fma(2, 0,  64));
        MATRIX_AMX_FMA64(matrix_amx_fma(3, 64, 64));
        MATRIX_AMX_FMA64(matrix_amx_fma(4, 0,  128));
        MATRIX_AMX_FMA64(matrix_amx_fma(5, 64, 128));
        MATRIX_AMX_FMA64(matrix_amx_fma(6, 0,  192));
        MATRIX_AMX_FMA64(matrix_amx_fma(7, 64, 192));
    }

    // Store all 64 Z rows -> 32x16 row-major `sums`
    for (uint64_t j = 0; j < 8; j++) {
        MATRIX_AMX_STZ(matrix_amx_ldst(8 * j + 0, sums + (0  + j) * 16));
        MATRIX_AMX_STZ(matrix_amx_ldst(8 * j + 1, sums + (0  + j) * 16 + 8));
        MATRIX_AMX_STZ(matrix_amx_ldst(8 * j + 2, sums + (8  + j) * 16));
        MATRIX_AMX_STZ(matrix_amx_ldst(8 * j + 3, sums + (8  + j) * 16 + 8));
        MATRIX_AMX_STZ(matrix_amx_ldst(8 * j + 4, sums + (16 + j) * 16));
        MATRIX_AMX_STZ(matrix_amx_ldst(8 * j + 5, sums + (16 + j) * 16 + 8));
        MATRIX_AMX_STZ(matrix_amx_ldst(8 * j + 6, sums + (24 + j) * 16));
        MATRIX_AMX_STZ(matrix_amx_ldst(8 * j + 7, sums + (24 + j) * 16 + 8));
    }

    MATRIX_AMX_CLR();
    return true;
}

#endif // Apple AMX

// MARK: - ARM SME2 & SME v1 Microkernels (64-byte SVL, XNU `doc/arm/sme.md` ABI-safe)

#if defined(__aarch64__) && defined(__APPLE__)

static inline bool matrix_sme2_sums_f32(const float *left, const float *right, uint64_t steps, float *sums) {
    uint64_t dormant = 0;
    // TPIDR2_EL0: non-zero means a caller owns dormant ZA state requiring lazy save; fall back safely.
    __asm__ volatile("mrs %0, S3_3_C13_C0_5" : "=r"(dormant));
    if (dormant) { return false; }

    const float *a = left, *b = right;
    float *c = sums;
    uint64_t pairs = steps >> 1;
    uint64_t odd = steps & 1;
    __asm__ volatile(
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p0.s\n"
        "ptrue pn8.s\n"
        "zero {za}\n"
        "cbz %[pairs], 3f\n"
        "ld1w {z0.s-z1.s}, pn8/z, [%[a]]\n"
        "ld1w {z2.s-z3.s}, pn8/z, [%[b]]\n"
        "add %[a], %[a], #128\n"
        "add %[b], %[b], #128\n"
        "1:\n"
        "ld1w {z4.s-z5.s}, pn8/z, [%[a]]\n"
        "fmopa za0.s, p0/m, p0/m, z0.s, z2.s\n"
        "fmopa za1.s, p0/m, p0/m, z0.s, z3.s\n"
        "ld1w {z6.s-z7.s}, pn8/z, [%[b]]\n"
        "fmopa za2.s, p0/m, p0/m, z1.s, z2.s\n"
        "fmopa za3.s, p0/m, p0/m, z1.s, z3.s\n"
        "add %[a], %[a], #128\n"
        "add %[b], %[b], #128\n"
        "subs %[pairs], %[pairs], #1\n"
        "b.eq 2f\n"
        "ld1w {z0.s-z1.s}, pn8/z, [%[a]]\n"
        "fmopa za0.s, p0/m, p0/m, z4.s, z6.s\n"
        "fmopa za1.s, p0/m, p0/m, z4.s, z7.s\n"
        "ld1w {z2.s-z3.s}, pn8/z, [%[b]]\n"
        "fmopa za2.s, p0/m, p0/m, z5.s, z6.s\n"
        "fmopa za3.s, p0/m, p0/m, z5.s, z7.s\n"
        "add %[a], %[a], #128\n"
        "add %[b], %[b], #128\n"
        "b 1b\n"
        "2:\n"
        "fmopa za0.s, p0/m, p0/m, z4.s, z6.s\n"
        "fmopa za1.s, p0/m, p0/m, z4.s, z7.s\n"
        "fmopa za2.s, p0/m, p0/m, z5.s, z6.s\n"
        "fmopa za3.s, p0/m, p0/m, z5.s, z7.s\n"
        "3:\n"
        "cbz %[odd], 4f\n"
        "ld1w {z0.s-z1.s}, pn8/z, [%[a]]\n"
        "ld1w {z2.s-z3.s}, pn8/z, [%[b]]\n"
        "fmopa za0.s, p0/m, p0/m, z0.s, z2.s\n"
        "fmopa za1.s, p0/m, p0/m, z0.s, z3.s\n"
        "fmopa za2.s, p0/m, p0/m, z1.s, z2.s\n"
        "fmopa za3.s, p0/m, p0/m, z1.s, z3.s\n"
        "4:\n"
        "add %[a], %[c], #2048\n"
        "mov w12, #0\n"
        "5: mov z0.s, p0/m, za0h.s[w12, 0]\n"
        "mov z1.s, p0/m, za1h.s[w12, 0]\n"
        "mov z2.s, p0/m, za2h.s[w12, 0]\n"
        "mov z3.s, p0/m, za3h.s[w12, 0]\n"
        "st1w {z0.s-z1.s}, pn8, [%[c]]\n"
        "st1w {z2.s-z3.s}, pn8, [%[a]]\n"
        "add %[c], %[c], #128\n"
        "add %[a], %[a], #128\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.ne 5b\n"
        "smstop\n"
        ".arch_extension nosme2\n"
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [pairs] "+r"(pairs)
        : [odd] "r"(odd)
        : "memory", "cc", "x12",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    return true;
}

static inline bool matrix_sme_sums_f32(const float *left, const float *right, uint64_t steps, float *sums) {
    uint64_t dormant = 0;
    __asm__ volatile("mrs %0, S3_3_C13_C0_5" : "=r"(dormant));
    if (dormant) { return false; }

    const float *a = left, *b = right;
    float *c = sums;
    uint64_t n = steps;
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
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [n] "+r"(n)
        :
        : "memory", "cc", "x12", "x13",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    return true;
}

/// 8-tile 32x16 FP64 SME/SME2 microkernel (`za0.d..za7.d`, modeled on Apple-M5-SME-Research).
static inline bool matrix_sme_sums_f64(const double *left, const double *right, uint64_t steps, double *sums) {
    uint64_t dormant = 0;
    __asm__ volatile("mrs %0, S3_3_C13_C0_5" : "=r"(dormant));
    if (dormant) { return false; }

    const double *a = left, *b = right;
    double *c = sums;
    uint64_t n = steps;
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
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [n] "+r"(n)
        :
        : "memory", "cc", "x12", "x13", "x14", "x15", "x16",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    return true;
}

#endif // Apple SME / SME2

// MARK: - ARM SVE Vector-Length-Agnostic Microkernels (Linux / ARMv9 SVE)

#if defined(__ARM_FEATURE_SVE)
static inline bool matrix_sve_sums_f32(const float *left, const float *right, uint64_t steps, float *sums) {
    uint64_t vl = svcntw();
    for (uint64_t i = 0; i < 32 * 32; i += vl) {
        svbool_t pg = svwhilelt_b32(i, (uint64_t)(32 * 32));
        svst1_f32(pg, sums + i, svdup_f32(0.0f));
    }
    for (uint64_t k = 0; k < steps; k++) {
        const float *a = left + k * 32;
        const float *b = right + k * 32;
        for (uint64_t r = 0; r < 32; r++) {
            float av = a[r];
            float *row = sums + r * 32;
            for (uint64_t col = 0; col < 32; col += vl) {
                svbool_t pg = svwhilelt_b32(col, (uint64_t)32);
                svfloat32_t acc = svld1_f32(pg, row + col);
                svfloat32_t bv = svld1_f32(pg, b + col);
                svst1_f32(pg, row + col, svmla_n_f32_m(pg, acc, bv, av));
            }
        }
    }
    return true;
}

static inline bool matrix_sve_sums_f64(const double *left, const double *right, uint64_t steps, double *sums) {
    uint64_t vl = svcntd();
    for (uint64_t i = 0; i < 32 * 16; i += vl) {
        svbool_t pg = svwhilelt_b64(i, (uint64_t)(32 * 16));
        svst1_f64(pg, sums + i, svdup_f64(0.0));
    }
    for (uint64_t k = 0; k < steps; k++) {
        const double *a = left + k * 32;
        const double *b = right + k * 16;
        for (uint64_t r = 0; r < 32; r++) {
            double av = a[r];
            double *row = sums + r * 16;
            for (uint64_t col = 0; col < 16; col += vl) {
                svbool_t pg = svwhilelt_b64(col, (uint64_t)16);
                svfloat64_t acc = svld1_f64(pg, row + col);
                svfloat64_t bv = svld1_f64(pg, b + col);
                svst1_f64(pg, row + col, svmla_n_f64_m(pg, acc, bv, av));
            }
        }
    }
    return true;
}
#endif

// MARK: - Safe ptrcheck Entry Points Imported into Swift `MatrixKit`

/// Computes `steps` outer products of 32-element `float` columns (`left`) and rows (`right`) into 32x32 `sums`
/// using the specified `backend` (`MATRIX_BACKEND_SME2`, `MATRIX_BACKEND_SME`, `MATRIX_BACKEND_AMX`, or `MATRIX_BACKEND_SVE`).
static inline bool matrix_unit_sums_f32(
    int32_t backend,
    const float *_Nonnull __counted_by(count) left __noescape,
    const float *_Nonnull __counted_by(count) right __noescape,
    long count,
    float *_Nonnull __counted_by(room) sums __noescape,
    long room
) {
    if (count < 32 || room < 32 * 32) { return false; }
    uint64_t steps = (uint64_t)count / 32;
#if defined(__aarch64__) && defined(__APPLE__)
    if (backend == MATRIX_BACKEND_SME2) { return matrix_sme2_sums_f32(left, right, steps, sums); }
    if (backend == MATRIX_BACKEND_SME)  { return matrix_sme_sums_f32(left, right, steps, sums); }
#if !defined(TARGET_OS_SIMULATOR) || !TARGET_OS_SIMULATOR
    if (backend == MATRIX_BACKEND_AMX)  { return matrix_amx_sums_f32(left, right, steps, sums); }
#endif
#elif defined(__ARM_FEATURE_SVE)
    if (backend == MATRIX_BACKEND_SVE)  { return matrix_sve_sums_f32(left, right, steps, sums); }
#endif
    (void)backend; (void)steps;
    return false;
}

/// Backward-compatible 32x32 FP32 entry point auto-dispatching to the best detected hardware unit.
static inline bool matrix_unit_sums(
    const float *_Nonnull __counted_by(count) left __noescape,
    const float *_Nonnull __counted_by(count) right __noescape,
    long count,
    float *_Nonnull __counted_by(room) sums __noescape,
    long room
) {
    return matrix_unit_sums_f32(matrix_detect_backend(), left, right, count, sums, room);
}

/// Computes `steps` outer products of 32-element `double` columns (`left`) and 16-element rows (`right`) into 32x16 `sums`
/// using the specified `backend` (`MATRIX_BACKEND_SME2`/`MATRIX_BACKEND_SME`, `MATRIX_BACKEND_AMX`, or `MATRIX_BACKEND_SVE`).
static inline bool matrix_unit_sums_f64(
    int32_t backend,
    const double *_Nonnull __counted_by(leftCount) left __noescape,
    long leftCount,
    const double *_Nonnull __counted_by(rightCount) right __noescape,
    long rightCount,
    double *_Nonnull __counted_by(room) sums __noescape,
    long room
) {
    if (leftCount < 32 || rightCount < 16 || room < 32 * 16) { return false; }
    uint64_t stepsA = (uint64_t)leftCount / 32;
    uint64_t stepsB = (uint64_t)rightCount / 16;
    uint64_t steps = stepsA < stepsB ? stepsA : stepsB;
#if defined(__aarch64__) && defined(__APPLE__)
    if (backend == MATRIX_BACKEND_SME2 || backend == MATRIX_BACKEND_SME) {
        return matrix_sme_sums_f64(left, right, steps, sums);
    }
#if !defined(TARGET_OS_SIMULATOR) || !TARGET_OS_SIMULATOR
    if (backend == MATRIX_BACKEND_AMX) {
        return matrix_amx_sums_f64(left, right, steps, sums);
    }
#endif
#elif defined(__ARM_FEATURE_SVE)
    if (backend == MATRIX_BACKEND_SVE) {
        return matrix_sve_sums_f64(left, right, steps, sums);
    }
#endif
    (void)backend; (void)steps;
    return false;
}

#if defined(__clang__)
#pragma clang assume_nonnull end
#endif

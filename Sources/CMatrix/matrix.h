// CMatrix/matrix.h
// The matrix unit of the processor, which Swift can't reach yet.
//
// Each function is one block of assembly or one leaf, from entering the mode of the unit to leaving it, so that nothing else can run in
// between: outside of that mode the compiler needs to know nothing about it, and no flags. What the unit does from M4 and A18 on is in sme.h, and what the older one does in amx.h.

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

/// How many bytes further a line of the cache begins. Numbers that the unit writes there need no second look at what was there before.
static inline long matrix_to_line(const void *_Nonnull __sized_by(size) memory __noescape, long size) { return (long)(-(uintptr_t)memory & 127); }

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

#include "sme.h"
#include "amx.h"

// CMatrix/amx.h
// Products by the matrix unit that Apple's processors had before M4 and A18. Apple never described it, but all processors that have it are made already, so what is true for them stays true.
//
// It has eight registers X and eight Y of 64 bytes, and 64 rows Z of as many. One instruction multiplies each number of a Y by each of an X, and adds that to W rows of Z: a tile. With W = 16 numbers in a register there are four
// tiles, whose rows take turns in Z, and with 8 there are eight. So each tile has the four steps of time that a sum takes until it is ready for the next one.

#pragma once

#ifdef MATRIX_APPLE
/// The operation is part of the instruction, and so is the number of the register that has the rest.
#define MATRIX_AMX(op, value) __asm__ volatile(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" : : "i"(op), "r"((uint64_t)(value)) : "memory")
#define MATRIX_AMX_MODE(on) __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + %0)" : : "i"(!(on)) : "memory")
enum { matrix_amx_ldx = 0, matrix_amx_ldy = 1, matrix_amx_stx = 2, matrix_amx_sty = 3, matrix_amx_ldz = 4, matrix_amx_stz = 5, matrix_amx_extr = 9, matrix_amx_fma64 = 10, matrix_amx_fms64 = 11, matrix_amx_fma32 = 12, matrix_amx_fms32 = 13 };

typedef const char *__unsafe_indexable matrix_from;
/// 64 bytes where the memory ends before they do.
struct matrix_amx_spare { char bytes[64]; };

/// A register, and the 64 bytes of memory that fill it or get what it has.
static inline __attribute__((always_inline)) uint64_t matrix_amx_at(long reg, matrix_from _Nonnull p) { return (uint64_t)reg << 56 | ((uint64_t)(uintptr_t)p & 0x00FFFFFFFFFFFFFFULL); }
/// The same for memory that may end before. Then what is there is copied, and zeros come after it.
static inline __attribute__((always_inline)) uint64_t matrix_amx_before(matrix_from _Nonnull end, long reg, matrix_from _Nonnull p, struct matrix_amx_spare *__single _Nonnull spare) {
    if (__builtin_expect((uintptr_t)p + 64 <= (uintptr_t)end, 1)) { return matrix_amx_at(reg, p); }
    for (long i = 0; i < 64; i++) { spare->bytes[i] = (uintptr_t)p + (uintptr_t)i < (uintptr_t)end ? p[i] : 0; }
    return matrix_amx_at(reg, spare->bytes);
}
/// For how many steps 64 bytes can be read before the memory ends.
static inline long matrix_amx_sure(matrix_from _Nonnull p, matrix_from _Nonnull end, long step, long steps) {
    const long room = (long)((uintptr_t)end - (uintptr_t)p) - 64;
    return room < 0 ? 0 : step == 0 || room / step >= steps ? steps : room / step + 1;
}

/// Some steps of one block: `down` registers of the left one and `across` of the right one are multiplied, and the products go to the tiles `to`. Each step fills registers of its own, which are then free for the next three.
/// - `isSure`: Whether the memory goes on for long enough.
static inline __attribute__((always_inline)) void matrix_amx_steps(matrix_from _Nonnull a, matrix_from _Nonnull left_end, matrix_from _Nonnull b, matrix_from _Nonnull right_end, long left_step, long left_group, long right_step,
                                                                   long steps, const uint64_t to[_Nonnull __counted_by(8)], uint64_t start, bool is_minus, const long W, const long R, const long down, const long across, const bool is_sure) {
    struct matrix_amx_spare left_spare[8], right_spare[8];
    for (long k = 0; k < steps; k += 8 / R) {
        #pragma clang loop unroll(full)
        for (long s = 0; s < 8 / R; s++) {
            if (k + s >= steps) { return; }
            #pragma clang loop unroll(full)
            for (long i = 0; i < across; i++) { MATRIX_AMX(matrix_amx_ldx, is_sure ? matrix_amx_at(s * 2 + i, b + i * 64) : matrix_amx_before(right_end, s * 2 + i, b + i * 64, &right_spare[s * 2 + i])); }
            #pragma clang loop unroll(full)
            for (long i = 0; i < down; i++) { MATRIX_AMX(matrix_amx_ldy, is_sure ? matrix_amx_at(s * R + i, a + i * left_group) : matrix_amx_before(left_end, s * R + i, a + i * left_group, &left_spare[s * R + i])); }
            #pragma clang loop unroll(full)
            for (long i = 0; i < down; i++) {
                #pragma clang loop unroll(full)
                for (long j = 0; j < across; j++) {
                    const uint64_t all = to[i * 2 + j] | start | (uint64_t)(s * 2 + j) * 64 << 10 | (uint64_t)(s * R + i) * 64;
                    if (W == 16) { if (is_minus) { MATRIX_AMX(matrix_amx_fms32, all); } else { MATRIX_AMX(matrix_amx_fma32, all); } } else { if (is_minus) { MATRIX_AMX(matrix_amx_fms64, all); } else { MATRIX_AMX(matrix_amx_fma64, all); } }
                }
            }
            a += left_step; b += right_step; start = 0;
        }
    }
}

/// The product as sme.h says it, for numbers of 1 << H bytes, of which a register has W. A block of the result has R registers of rows and two of columns.
static inline __attribute__((always_inline)) void matrix_amx_run(matrix_from _Nonnull left, matrix_from _Nonnull left_end, matrix_from _Nonnull right, matrix_from _Nonnull right_end, char *__unsafe_indexable _Nonnull out,
                                                                 char *__unsafe_indexable _Nonnull out_end, struct matrix_work w, const long H, const long W, const long R) {
    const long left_step = w.left_step << H, left_group = w.left_group << H, right_step = w.right_step << H, right_group = w.right_group << H, stride = w.stride << H;
    struct matrix_amx_spare last;
    MATRIX_AMX_MODE(true);
    for (long x = 0; x < w.columns; x += 2 * W) {
        const long wide = w.columns - x < 2 * W ? w.columns - x : 2 * W, across = (wide + W - 1) / W, below = w.is_upper && x + 2 * W < w.rows ? x + 2 * W : w.rows;
        for (long y = 0; y < below; y += R * W) {
            const long high = below - y < R * W ? below - y : R * W, down = (high + W - 1) / W;
            matrix_from a = left + y / W * left_group, b = right + x / (4 * W) * right_group + (x % (4 * W) << H);
            char *__unsafe_indexable c = out + y * stride + (x << H);
            // Only what is part of the result changes: the first so many rows and columns of the last tiles.
            uint64_t to[8];
            for (long t = 0; t < 2 * R; t++) {
                const long r = high - t / 2 * W, s = wide - t % 2 * W;
                to[t] = (uint64_t)t << 20 | (r < W ? 2ULL << 37 | (uint64_t)r << 32 : 0) | (s < W ? 2ULL << 46 | (uint64_t)s << 41 : 0);
            }
#define MATRIX_ROW(r, s) ((r) % W * 2 * R + (r) / W * 2 + (s))
            // If nothing is there that has to stay, the first product is the whole sum.
            if (!w.is_fresh || wide % W != 0) {
                for (long r = 0; r < high; r++) { for (long s = 0; s < across; s++) { MATRIX_AMX(matrix_amx_ldz, matrix_amx_before(out_end, MATRIX_ROW(r, s), c + r * stride + s * 64, &last)); } }
            }
            const uint64_t start = w.is_fresh ? 1ULL << 27 : 0;
            const long left_sure = matrix_amx_sure(a + (down - 1) * left_group, left_end, left_step, w.steps), right_sure = matrix_amx_sure(b + (across - 1) * 64, right_end, right_step, w.steps);
            const long sure = left_sure < right_sure ? left_sure : right_sure;
            if (down == R && across == 2) { matrix_amx_steps(a, left_end, b, right_end, left_step, left_group, right_step, sure, to, start, w.is_minus, W, R, R, 2, true); }
            else { matrix_amx_steps(a, left_end, b, right_end, left_step, left_group, right_step, sure, to, start, w.is_minus, W, R, down, across, true); }
            if (sure < w.steps) {
                matrix_amx_steps(a + sure * left_step, left_end, b + sure * right_step, right_end, left_step, left_group, right_step, w.steps - sure, to, sure == 0 ? start : 0, w.is_minus, W, R, down, across, false);
            }
            for (long r = 0; r < high; r++) {
                for (long s = 0; s < across; s++) {
                    char *__unsafe_indexable to = c + r * stride + s * 64;
                    if (__builtin_expect((uintptr_t)to + 64 <= (uintptr_t)out_end, 1)) { MATRIX_AMX(matrix_amx_stz, matrix_amx_at(MATRIX_ROW(r, s), to)); continue; }
                    MATRIX_AMX(matrix_amx_stz, matrix_amx_at(MATRIX_ROW(r, s), last.bytes));
                    for (long i = 0; i < 64 && (uintptr_t)to + (uintptr_t)i < (uintptr_t)out_end; i++) { to[i] = last.bytes[i]; }
                }
            }
#undef MATRIX_ROW
        }
    }
    MATRIX_AMX_MODE(false);
}

/// Writes the columns of some rows as rows, as sme.h says it. W rows go into the tiles side by side, and come out of them column by column.
static inline __attribute__((always_inline)) void matrix_amx_run_turn(matrix_from _Nonnull from, matrix_from _Nonnull from_end, char *__unsafe_indexable _Nonnull out, char *__unsafe_indexable _Nonnull out_end, struct matrix_work w,
                                                                      const long H, const long W) {
    const long tiles = 64 / W, step = w.left_step << H, stride = w.stride << H;
    struct matrix_amx_spare last;
    MATRIX_AMX_MODE(true);
    for (long y = 0; y < w.rows; y += W) {
        const long high = w.rows - y < W ? w.rows - y : W;
        char *__unsafe_indexable c = out + y / W * (w.right_group << H);
        for (long x = 0; x < w.columns; x += 64) {
            const long wide = w.columns - x < 64 ? w.columns - x : 64;
            for (long r = 0; r < high; r++) { for (long t = 0; t * W < wide; t++) { MATRIX_AMX(matrix_amx_ldz, matrix_amx_before(from_end, r * tiles + t, from + (y + r) * step + (x << H) + t * 64, &last)); } }
            for (long i = 0; i < wide; i++) {
                char *__unsafe_indexable to = c + (x + i) * stride;
                const uint64_t column = (uint64_t)((i % W << H) + i / W) << 20 | (uint64_t)(W == 16) << 28 | (uint64_t)(i % 8 * 64);
                if (high == W) { MATRIX_AMX(matrix_amx_extr, column); MATRIX_AMX(matrix_amx_sty, matrix_amx_at(i % 8, to)); continue; }
                // What comes after the last row stays.
                const long size = high << H;
                MATRIX_AMX(matrix_amx_ldy, matrix_amx_before(out_end, i % 8, to, &last));
                MATRIX_AMX(matrix_amx_extr, column | 2ULL << 37 | (uint64_t)high << 32);
                if ((uintptr_t)to + 64 <= (uintptr_t)out_end) { MATRIX_AMX(matrix_amx_sty, matrix_amx_at(i % 8, to)); continue; }
                MATRIX_AMX(matrix_amx_sty, matrix_amx_at(i % 8, last.bytes));
                for (long k = 0; k < size; k++) { to[k] = last.bytes[k]; }
            }
        }
    }
    MATRIX_AMX_MODE(false);
}
/// Copies rows, so that what the unit reads next comes from it and not from the cache of a core. What is left of a row after the last 64 bytes, the core copies.
static inline void matrix_amx_run_copy(matrix_from _Nonnull from, char *__unsafe_indexable _Nonnull out, long rows, long size, long step, long stride) {
    MATRIX_AMX_MODE(true);
    for (long r = 0; r < rows; r++) {
        matrix_from a = from + r * step;
        char *__unsafe_indexable c = out + r * stride;
        long i = 0;
        for (; i + 64 <= size; i += 64) { MATRIX_AMX(matrix_amx_ldx, matrix_amx_at(i / 64 % 8, a + i)); MATRIX_AMX(matrix_amx_stx, matrix_amx_at(i / 64 % 8, c + i)); }
        for (; i < size; i++) { c[i] = a[i]; }
    }
    MATRIX_AMX_MODE(false);
}
#define MATRIX_AMX_COPY(H, a, c) matrix_amx_run_copy((matrix_from)(a), (char *__unsafe_indexable)(c), w.rows, w.columns << H, w.left_step << H, w.stride << H); return true;
#define MATRIX_AMX_TURN(H, W, a, lefts, c, room) \
    matrix_amx_run_turn((matrix_from)(a), (matrix_from)((a) + (lefts)), (char *__unsafe_indexable)(c), (char *__unsafe_indexable)((c) + (room)), w, H, W); return true;
#define MATRIX_AMX_BODY(type, H, W, R, a, lefts, b, rights, c, room) \
    matrix_amx_run((matrix_from)(a), (matrix_from)((a) + (lefts)), (matrix_from)(b), (matrix_from)((b) + (rights)), \
                   (char *__unsafe_indexable)(c), (char *__unsafe_indexable)((c) + (room)), w, H, W, R); return true;
#else
#define MATRIX_AMX_COPY(H, a, c) return false;
#define MATRIX_AMX_TURN(H, W, a, lefts, c, room) return false;
#define MATRIX_AMX_BODY(type, H, W, R, a, lefts, b, rights, c, room) return false;
#endif

// The same functions as in sme.h, for both kinds of numbers.
#define MATRIX_AMX_FUNCTIONS(type, H, W, R) \
    static inline bool matrix_amx_##type##_product(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, const type *_Nonnull __counted_by(rights) right __noescape, long rights, \
                                                   type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { \
        if (!matrix_fits(lefts, 0, w.rows, W, w.left_step, w.left_group, w.steps) || !matrix_fits(rights, 0, w.columns, 4 * W, w.right_step, w.right_group, w.steps) \
            || !matrix_fits(room, 0, w.columns, w.columns, w.stride, 0, w.rows)) { __builtin_trap(); } \
        const type *__unsafe_indexable a = left, *__unsafe_indexable b = right; type *__unsafe_indexable c = out; \
        MATRIX_AMX_BODY(type, H, W, R, a, lefts, b, rights, c, room) } \
    static inline bool matrix_amx_##type##_product_within(type *_Nonnull __counted_by(room) all __noescape, long room, long left, long right, long out, struct matrix_work w) { \
        if (!matrix_fits(room, left, w.rows, W, w.left_step, w.left_group, w.steps) || !matrix_fits(room, right, w.columns, 4 * W, w.right_step, w.right_group, w.steps) \
            || !matrix_fits(room, out, w.columns, w.columns, w.stride, 0, w.rows)) { __builtin_trap(); } \
        type *__unsafe_indexable a = all; \
        MATRIX_AMX_BODY(type, H, W, R, a + left, room - left, a + right, room - right, a + out, room - out) } \
    static inline bool matrix_amx_##type##_product_beside(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, type *_Nonnull __counted_by(room) all __noescape, long room, \
                                                          long right, long out, struct matrix_work w) { \
        if (!matrix_fits(lefts, 0, w.rows, W, w.left_step, w.left_group, w.steps) || !matrix_fits(room, right, w.columns, 4 * W, w.right_step, w.right_group, w.steps) \
            || !matrix_fits(room, out, w.columns, w.columns, w.stride, 0, w.rows)) { __builtin_trap(); } \
        const type *__unsafe_indexable b = left; type *__unsafe_indexable a = all; \
        MATRIX_AMX_BODY(type, H, W, R, b, lefts, a + right, room - right, a + out, room - out) } \
    static inline bool matrix_amx_##type##_copy(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { \
        if (!matrix_fits(lefts, 0, w.columns, w.columns, w.left_step, 0, w.rows) || !matrix_fits(room, 0, w.columns, w.columns, w.stride, 0, w.rows)) { __builtin_trap(); } \
        const type *__unsafe_indexable a = left; type *__unsafe_indexable c = out; \
        MATRIX_AMX_COPY(H, a, c) } \
    static inline bool matrix_amx_##type##_turn(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { \
        if (!matrix_fits(lefts, 0, w.columns, w.columns, w.left_step, 0, w.rows) || !matrix_fits(room, 0, w.rows, W, w.stride, w.right_group, w.columns)) { __builtin_trap(); } \
        const type *__unsafe_indexable a = left; type *__unsafe_indexable c = out; \
        MATRIX_AMX_TURN(H, W, a, lefts, c, room) } \
    static inline bool matrix_amx_##type##_turn_within(type *_Nonnull __counted_by(room) all __noescape, long room, long left, long out, struct matrix_work w) { \
        if (!matrix_fits(room, left, w.columns, w.columns, w.left_step, 0, w.rows) || !matrix_fits(room, out, w.rows, W, w.stride, w.right_group, w.columns)) { __builtin_trap(); } \
        type *__unsafe_indexable a = all; \
        MATRIX_AMX_TURN(H, W, a + left, room - left, a + out, room - out) }

MATRIX_AMX_FUNCTIONS(float, 2, 16, 2)
MATRIX_AMX_FUNCTIONS(double, 3, 8, 4)

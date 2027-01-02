// CMatrix/sme.h
// What the matrix unit does to whole matrices: products, a matrix times a vector from both sides, and moving numbers.
//
// The unit belongs to several cores together. It reads from and writes to their second cache, runs some hundred steps behind the core that feeds it, and the core has to wait whenever it wants to see a result. So each
// function here enters the mode of the unit once, and does all of its loops in there.
//
// Each block of assembly comes in two kinds, for `float` and `double`. What differs is in these names:
//   T   the kind of number in a register: s, d
//   L   the same in the name of a load or store: w, d
//   H   the shift that makes bytes of numbers: 2, 3
//   W   how many numbers a vector has: 16, 8. W2 and W4 are two and four times that, HW is the shift of a vector: 6
// A tile has W rows and W columns. Four of them are in use, so that each has the four steps of time that a sum takes until it is ready for the next one.

#pragma once

/// Where the numbers are, and what to do. All distances are counted in numbers.
struct matrix_work {
    /// Of the result.
    long rows, columns;
    /// How many products are added up for each number of it.
    long steps;
    /// From one step to the next, and from some rows or columns to the next W or 4 · W ones. Numbers that were never moved have groups that are as far apart as they are wide.
    long left_step, left_group, right_step, right_group;
    /// Between two rows of the result.
    long stride;
    /// The first says that the result begins with zeros, and not with what is there. The second, that only what is on or above its diagonal matters.
    bool is_fresh, is_upper;
    /// Products are taken away, and not added.
    bool is_minus;
};
/// What the assembly reads. It has the addresses too.
struct matrix_job {
    const void *__unsafe_indexable _Nullable left, *__unsafe_indexable _Nullable right;
    void *__unsafe_indexable _Nullable out;
    long rows, columns, steps, left_step, left_group, right_step, right_group, stride, flags;
};

#define MATRIX_BEGIN ".arch_extension sme2\n.arch_extension sme-f64f64\nsmstart\n"
#define MATRIX_END "smstop\n.arch_extension nosme-f64f64\n.arch_extension nosme2\n.arch_extension nosme\n"
#define MATRIX_ALL_NUMBERS "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28"
// left: x0, right: x3, out: x6. rows: x9, columns: x10, steps: x11. left: x1 to the next step, x2 to the next group. right: x4, x5. x7: to the next row of the result. flags: x26.
#define MATRIX_READ_JOB "ldp x0, x3, [%[job]]\nldp x6, x9, [%[job], #16]\nldp x10, x11, [%[job], #32]\nldp x1, x2, [%[job], #48]\nldp x4, x5, [%[job], #64]\nldp x7, x26, [%[job], #80]\n"

// How much of a row exists, for the four rows that are read or written at once: pn8 … pn11, with x10 numbers left in the row and x25 rows left. Where there is no row, nothing is read or written.
#define MATRIX_WHOLE_ROWS(T, V) "whilelt pn8." T ", xzr, x10, " V "\nwhilelt pn9." T ", xzr, x10, " V "\nwhilelt pn10." T ", xzr, x10, " V "\nwhilelt pn11." T ", xzr, x10, " V "\n"
#define MATRIX_FEW_ROWS(T, V) \
    "cmp x25, #1\ncsel x28, x10, xzr, gt\nwhilelt pn9." T ", xzr, x28, " V "\n" \
    "cmp x25, #2\ncsel x28, x10, xzr, gt\nwhilelt pn10." T ", xzr, x28, " V "\nwhilelt pn11." T ", xzr, xzr, " V "\n"
// Four rows at x23, each four or two vectors wide. The registers are such that the vectors of one tile follow each other. x27: two rows further.
#define MATRIX_ROWS_4(OP, T, H, Z) \
    OP " {z16." T ", z20." T ", z24." T ", z28." T "}, pn8" Z ", [x23]\n" OP " {z17." T ", z21." T ", z25." T ", z29." T "}, pn9" Z ", [x23, x7, lsl #" H "]\n" \
    OP " {z18." T ", z22." T ", z26." T ", z30." T "}, pn10" Z ", [x27]\n" OP " {z19." T ", z23." T ", z27." T ", z31." T "}, pn11" Z ", [x27, x7, lsl #" H "]\n"
#define MATRIX_ROWS_2(OP, T, H, Z) \
    OP " {z16." T ", z24." T "}, pn8" Z ", [x23]\n" OP " {z17." T ", z25." T "}, pn9" Z ", [x23, x7, lsl #" H "]\n" \
    OP " {z18." T ", z26." T "}, pn10" Z ", [x27]\n" OP " {z19." T ", z27." T "}, pn11" Z ", [x27, x7, lsl #" H "]\n"
// The next four rows: back to `again` while there are any, and the tile isn't full.
#define MATRIX_NEXT_ROWS(H, W, again) "add x23, x23, x7, lsl #(" H " + 2)\nadd w12, w12, #4\nsub x25, x25, #4\ncmp x25, #0\nccmp w12, #" W ", #4, gt\nb.ne " again "\n"
#define MATRIX_NEXT_ROWS_2(H, HW, again, out) "add x23, x23, x7, lsl #(" H " + 2)\nadd w12, w12, #4\nsub x25, x25, #4\ncmp x25, #0\nb.le " out "f\ntbz w12, #(" HW " - " H " + 1), " again "\n" out ":\n"
// One vector of the left and four of the right one.
#define MATRIX_OUTER_4(OP, T, a, b0, b1, b2, b3) \
    OP " za0." T ", p0/m, p0/m, " a "." T ", " b0 "." T "\n" OP " za1." T ", p0/m, p0/m, " a "." T ", " b1 "." T "\n" \
    OP " za2." T ", p0/m, p0/m, " a "." T ", " b2 "." T "\n" OP " za3." T ", p0/m, p0/m, " a "." T ", " b3 "." T "\n"
// Two of each.
#define MATRIX_OUTER_2(OP, T, a0, a1, b0, b1) \
    OP " za0." T ", p0/m, p0/m, " a0 "." T ", " b0 "." T "\n" OP " za1." T ", p0/m, p0/m, " a0 "." T ", " b1 "." T "\n" \
    OP " za2." T ", p0/m, p0/m, " a1 "." T ", " b0 "." T "\n" OP " za3." T ", p0/m, p0/m, " a1 "." T ", " b1 "." T "\n"

// The result is made in blocks of W rows and 4 · W columns, or of 2 · W rows if there are no more than 2 · W columns left. A block is read into the tiles, gets all of its products, and is written again.
#define MATRIX_PRODUCT(OP, T, L, H, W, W2, W4, HW) __asm__ volatile( \
    MATRIX_BEGIN MATRIX_READ_JOB "ptrue p0." T "\nmov x8, #0\n" \
    /* Some columns. x10: how many are left. x8: how many are done. x20 and x21 go down the left one and the result, and x22 says how many rows are left. */ \
    "10: mov x20, x0\nmov x21, x6\nmov x22, x9\n" \
    "tbz x26, #1, 11f\nadd x22, x8, #" W4 "\ncmp x22, x9\ncsel x22, x22, x9, lt\n" \
    "11: cmp x10, #" W2 "\nb.le 50f\n" \
    MATRIX_WHOLE_ROWS(T, "vlx4") \
    "20: whilelt p1." T ", xzr, x22\nzero {za}\ntbnz x26, #0, 30f\n" \
    "mov x25, x22\nmov w12, #0\nmov x23, x21\n" \
    "21: cmp x25, #4\nb.ge 22f\n" MATRIX_FEW_ROWS(T, "vlx4") "22: add x27, x23, x7, lsl #(" H " + 1)\n" \
    MATRIX_ROWS_4("ld1" L, T, H, "/z") \
    "mova za0h." T "[w12, 0:3], {z16." T "-z19." T "}\nmova za1h." T "[w12, 0:3], {z20." T "-z23." T "}\n" \
    "mova za2h." T "[w12, 0:3], {z24." T "-z27." T "}\nmova za3h." T "[w12, 0:3], {z28." T "-z31." T "}\n" \
    MATRIX_NEXT_ROWS(H, W, "21b") \
    /* The products, four steps at a time. */ \
    "30: mov x16, x20\nmov x17, x3\nsubs x25, x11, #4\nb.lt 32f\n" \
    "31: add x27, x16, x1, lsl #(" H " + 1)\nadd x28, x17, x4, lsl #(" H " + 1)\n" \
    "ld1" L " {z0." T "}, p1/z, [x16]\nld1" L " {z1." T "}, p1/z, [x16, x1, lsl #" H "]\nld1" L " {z2." T "}, p1/z, [x27]\nld1" L " {z3." T "}, p1/z, [x27, x1, lsl #" H "]\n" \
    "ld1" L " {z16." T "-z19." T "}, pn8/z, [x17]\nld1" L " {z20." T "-z23." T "}, pn8/z, [x17, x4, lsl #" H "]\n" \
    "ld1" L " {z24." T "-z27." T "}, pn8/z, [x28]\nld1" L " {z28." T "-z31." T "}, pn8/z, [x28, x4, lsl #" H "]\n" \
    "add x16, x16, x1, lsl #(" H " + 2)\nadd x17, x17, x4, lsl #(" H " + 2)\n" \
    MATRIX_OUTER_4(OP, T, "z0", "z16", "z17", "z18", "z19") MATRIX_OUTER_4(OP, T, "z1", "z20", "z21", "z22", "z23") \
    MATRIX_OUTER_4(OP, T, "z2", "z24", "z25", "z26", "z27") MATRIX_OUTER_4(OP, T, "z3", "z28", "z29", "z30", "z31") \
    "subs x25, x25, #4\nb.ge 31b\n" \
    "32: adds x25, x25, #4\nb.eq 40f\n" \
    "33: ld1" L " {z0." T "}, p1/z, [x16]\nld1" L " {z16." T "-z19." T "}, pn8/z, [x17]\nadd x16, x16, x1, lsl #" H "\nadd x17, x17, x4, lsl #" H "\n" \
    MATRIX_OUTER_4(OP, T, "z0", "z16", "z17", "z18", "z19") "subs x25, x25, #1\nb.ne 33b\n" \
    "40: cmp x22, #" W "\nb.ge 41f\n" MATRIX_WHOLE_ROWS(T, "vlx4") "41: mov x25, x22\nmov w12, #0\nmov x23, x21\n" \
    "42: cmp x25, #4\nb.ge 43f\n" MATRIX_FEW_ROWS(T, "vlx4") "43: add x27, x23, x7, lsl #(" H " + 1)\n" \
    "mova {z16." T "-z19." T "}, za0h." T "[w12, 0:3]\nmova {z20." T "-z23." T "}, za1h." T "[w12, 0:3]\n" \
    "mova {z24." T "-z27." T "}, za2h." T "[w12, 0:3]\nmova {z28." T "-z31." T "}, za3h." T "[w12, 0:3]\n" \
    MATRIX_ROWS_4("st1" L, T, H, "") MATRIX_NEXT_ROWS(H, W, "42b") \
    "add x20, x20, x2, lsl #" H "\nadd x21, x21, x7, lsl #" HW "\nsubs x22, x22, #" W "\nb.gt 20b\n" \
    "add x3, x3, x5, lsl #" H "\nadd x6, x6, #256\nadd x8, x8, #" W4 "\nsubs x10, x10, #" W4 "\nb.gt 10b\nb 99f\n" \
    /* The same for the last columns: z0 … z3 and x16 for the upper tiles, z4 … z7 and x15 for the lower ones. */ \
    "50:" MATRIX_WHOLE_ROWS(T, "vlx2") \
    "60: whilelt {p2." T ", p3." T "}, xzr, x22\nzero {za}\ntbnz x26, #0, 70f\n" \
    "mov x25, x22\nmov w12, #0\nmov x23, x21\n" \
    "61: cmp x25, #4\nb.ge 62f\n" MATRIX_FEW_ROWS(T, "vlx2") "62: add x27, x23, x7, lsl #(" H " + 1)\n" \
    MATRIX_ROWS_2("ld1" L, T, H, "/z") \
    "tbnz w12, #(" HW " - " H "), 63f\nmova za0h." T "[w12, 0:3], {z16." T "-z19." T "}\nmova za1h." T "[w12, 0:3], {z24." T "-z27." T "}\nb 64f\n" \
    "63: and w13, w12, #(" W " - 1)\nmova za2h." T "[w13, 0:3], {z16." T "-z19." T "}\nmova za3h." T "[w13, 0:3], {z24." T "-z27." T "}\n" \
    "64: " MATRIX_NEXT_ROWS_2(H, HW, "61b", "65") \
    "70: mov x16, x20\nadd x15, x20, x2, lsl #" H "\nmov x17, x3\nsubs x25, x11, #4\nb.lt 72f\n" \
    "71: add x27, x16, x1, lsl #(" H " + 1)\nadd x14, x15, x1, lsl #(" H " + 1)\nadd x28, x17, x4, lsl #(" H " + 1)\n" \
    "ld1" L " {z0." T "}, p2/z, [x16]\nld1" L " {z1." T "}, p2/z, [x16, x1, lsl #" H "]\nld1" L " {z2." T "}, p2/z, [x27]\nld1" L " {z3." T "}, p2/z, [x27, x1, lsl #" H "]\n" \
    "ld1" L " {z4." T "}, p3/z, [x15]\nld1" L " {z5." T "}, p3/z, [x15, x1, lsl #" H "]\nld1" L " {z6." T "}, p3/z, [x14]\nld1" L " {z7." T "}, p3/z, [x14, x1, lsl #" H "]\n" \
    "ld1" L " {z16." T "-z17." T "}, pn8/z, [x17]\nld1" L " {z18." T "-z19." T "}, pn8/z, [x17, x4, lsl #" H "]\n" \
    "ld1" L " {z20." T "-z21." T "}, pn8/z, [x28]\nld1" L " {z22." T "-z23." T "}, pn8/z, [x28, x4, lsl #" H "]\n" \
    "add x16, x16, x1, lsl #(" H " + 2)\nadd x15, x15, x1, lsl #(" H " + 2)\nadd x17, x17, x4, lsl #(" H " + 2)\n" \
    MATRIX_OUTER_2(OP, T, "z0", "z4", "z16", "z17") MATRIX_OUTER_2(OP, T, "z1", "z5", "z18", "z19") \
    MATRIX_OUTER_2(OP, T, "z2", "z6", "z20", "z21") MATRIX_OUTER_2(OP, T, "z3", "z7", "z22", "z23") \
    "subs x25, x25, #4\nb.ge 71b\n" \
    "72: adds x25, x25, #4\nb.eq 80f\n" \
    "73: ld1" L " {z0." T "}, p2/z, [x16]\nld1" L " {z4." T "}, p3/z, [x15]\nld1" L " {z16." T "-z17." T "}, pn8/z, [x17]\n" \
    "add x16, x16, x1, lsl #" H "\nadd x15, x15, x1, lsl #" H "\nadd x17, x17, x4, lsl #" H "\n" \
    MATRIX_OUTER_2(OP, T, "z0", "z4", "z16", "z17") "subs x25, x25, #1\nb.ne 73b\n" \
    "80: cmp x22, #" W2 "\nb.ge 81f\n" MATRIX_WHOLE_ROWS(T, "vlx2") "81: mov x25, x22\nmov w12, #0\nmov x23, x21\n" \
    "82: cmp x25, #4\nb.ge 83f\n" MATRIX_FEW_ROWS(T, "vlx2") "83: add x27, x23, x7, lsl #(" H " + 1)\n" \
    "tbnz w12, #(" HW " - " H "), 84f\nmova {z16." T "-z19." T "}, za0h." T "[w12, 0:3]\nmova {z24." T "-z27." T "}, za1h." T "[w12, 0:3]\nb 85f\n" \
    "84: and w13, w12, #(" W " - 1)\nmova {z16." T "-z19." T "}, za2h." T "[w13, 0:3]\nmova {z24." T "-z27." T "}, za3h." T "[w13, 0:3]\n" \
    "85: " MATRIX_ROWS_2("st1" L, T, H, "") MATRIX_NEXT_ROWS_2(H, HW, "82b", "86") \
    "add x20, x20, x2, lsl #(" H " + 1)\nadd x21, x21, x7, lsl #(" HW " + 1)\nsubs x22, x22, #" W2 "\nb.gt 60b\n" \
    "99: " MATRIX_END : : [job] "r"(address) : "memory", "cc", MATRIX_ALL_NUMBERS, MATRIX_ALL_VECTORS)

// Rows become columns. W rows go into four tiles side by side, and come out of them column by column. Where there is no row, the last one is read again, and its numbers aren't written.
#define MATRIX_TURN(T, L, H, W, W4, HW) __asm__ volatile( \
    MATRIX_BEGIN MATRIX_READ_JOB \
    "10: whilelt p1." T ", xzr, x9\nmov x20, x0\nmov x21, x6\nmov x22, x10\n" \
    "20: whilelt pn8." T ", xzr, x22, vlx4\nmov x23, x20\nmov w12, #0\nmov x25, x9\n" \
    "21: add x24, x23, x1, lsl #" H "\ncmp x25, #2\ncsel x24, x24, x23, ge\nadd x27, x23, x1, lsl #(" H " + 1)\ncsel x27, x27, x24, gt\nadd x28, x27, x1, lsl #" H "\ncmp x25, #4\ncsel x28, x28, x27, ge\n" \
    "ld1" L " {z16." T ", z20." T ", z24." T ", z28." T "}, pn8/z, [x23]\nld1" L " {z17." T ", z21." T ", z25." T ", z29." T "}, pn8/z, [x24]\n" \
    "ld1" L " {z18." T ", z22." T ", z26." T ", z30." T "}, pn8/z, [x27]\nld1" L " {z19." T ", z23." T ", z27." T ", z31." T "}, pn8/z, [x28]\n" \
    "mova za0h." T "[w12, 0:3], {z16." T "-z19." T "}\nmova za1h." T "[w12, 0:3], {z20." T "-z23." T "}\n" \
    "mova za2h." T "[w12, 0:3], {z24." T "-z27." T "}\nmova za3h." T "[w12, 0:3], {z28." T "-z31." T "}\n" \
    "add x23, x23, x1, lsl #(" H " + 2)\nadd w12, w12, #4\nsub x25, x25, #4\ncmp x25, #0\nccmp w12, #" W ", #4, gt\nb.ne 21b\n" \
    "mov x25, x22\n" \
    MATRIX_COLUMNS_OUT("za0v", T, L, H, W) MATRIX_COLUMNS_OUT("za1v", T, L, H, W) MATRIX_COLUMNS_OUT("za2v", T, L, H, W) MATRIX_COLUMNS_OUT("za3v", T, L, H, W) \
    "30: add x20, x20, #256\nsubs x22, x22, #" W4 "\nb.gt 20b\n" \
    "add x0, x0, x1, lsl #" HW "\nadd x6, x6, x5, lsl #" H "\nsubs x9, x9, #" W "\nb.gt 10b\n" \
    MATRIX_END : : [job] "r"(address) : "memory", "cc", MATRIX_ALL_NUMBERS, MATRIX_ALL_VECTORS)
#define MATRIX_COLUMNS_OUT(tile, T, L, H, W) \
    "mov w12, #0\n" \
    "1: mova {z0." T "-z3." T "}, " tile "." T "[w12, 0:3]\nadd x27, x21, x7, lsl #(" H " + 1)\ncmp x25, #4\nb.lt 2f\n" \
    "st1" L " {z0." T "}, p1, [x21]\nst1" L " {z1." T "}, p1, [x21, x7, lsl #" H "]\nst1" L " {z2." T "}, p1, [x27]\nst1" L " {z3." T "}, p1, [x27, x7, lsl #" H "]\n" \
    "add x21, x21, x7, lsl #(" H " + 2)\nadd w12, w12, #4\nsubs x25, x25, #4\nb.eq 30f\ncmp w12, #" W "\nb.ne 1b\nb 3f\n" \
    "2: st1" L " {z0." T "}, p1, [x21]\ncmp x25, #2\nb.lt 30f\nst1" L " {z1." T "}, p1, [x21, x7, lsl #" H "]\nb.eq 30f\nst1" L " {z2." T "}, p1, [x27]\nb 30f\n3:\n"

// Rows of a square become its columns in their own place. Two squares of W rows that lie across from each other go into a tile each, and each comes out where the other one was. `rows` is a multiple of W.
#define MATRIX_FOUR_AT(OP, T, L, H, Z, z0, z1, z2, z3, at) \
    "add x27, " at ", x1, lsl #(" H " + 1)\n" OP L " {" z0 "." T "}, p0" Z ", [" at "]\n" OP L " {" z1 "." T "}, p0" Z ", [" at ", x1, lsl #" H "]\n" OP L " {" z2 "." T "}, p0" Z ", [x27]\n" OP L " {" z3 "." T "}, p0" Z ", [x27, x1, lsl #" H "]\n" \
    "add " at ", " at ", x1, lsl #(" H " + 2)\n"
#define MATRIX_TURN_OVER(T, L, H, W, HW) __asm__ volatile( \
    MATRIX_BEGIN MATRIX_READ_JOB "ptrue p0." T "\nmov x20, x0\nmov x21, x0\nmov x22, #0\n" \
    /* x20: a row of squares. x21: the column of them that belongs to it. x22: how many numbers are before the diagonal. */ \
    "10: mov x23, x20\nmov x24, x21\nmov x25, x22\ncbz x25, 30f\n" \
    "20: mov x16, x23\nmov x17, x24\nmov w12, #0\n" \
    "21: " MATRIX_FOUR_AT("ld1", T, L, H, "/z", "z16", "z17", "z18", "z19", "x16") MATRIX_FOUR_AT("ld1", T, L, H, "/z", "z20", "z21", "z22", "z23", "x17") \
    "mova za0h." T "[w12, 0:3], {z16." T "-z19." T "}\nmova za1h." T "[w12, 0:3], {z20." T "-z23." T "}\nadd w12, w12, #4\ncmp w12, #" W "\nb.ne 21b\n" \
    "mov x16, x23\nmov x17, x24\nmov w12, #0\n" \
    "22: mova {z16." T "-z19." T "}, za1v." T "[w12, 0:3]\nmova {z20." T "-z23." T "}, za0v." T "[w12, 0:3]\n" \
    MATRIX_FOUR_AT("st1", T, L, H, "", "z16", "z17", "z18", "z19", "x16") MATRIX_FOUR_AT("st1", T, L, H, "", "z20", "z21", "z22", "z23", "x17") \
    "add w12, w12, #4\ncmp w12, #" W "\nb.ne 22b\n" \
    "add x23, x23, #64\nadd x24, x24, x1, lsl #" HW "\nsubs x25, x25, #" W "\nb.ne 20b\n" \
    "30: mov x16, x23\nmov w12, #0\n" \
    "31: " MATRIX_FOUR_AT("ld1", T, L, H, "/z", "z16", "z17", "z18", "z19", "x16") "mova za0h." T "[w12, 0:3], {z16." T "-z19." T "}\nadd w12, w12, #4\ncmp w12, #" W "\nb.ne 31b\n" \
    "mov x16, x23\nmov w12, #0\n" \
    "32: mova {z16." T "-z19." T "}, za0v." T "[w12, 0:3]\n" MATRIX_FOUR_AT("st1", T, L, H, "", "z16", "z17", "z18", "z19", "x16") "add w12, w12, #4\ncmp w12, #" W "\nb.ne 32b\n" \
    "add x20, x20, x1, lsl #" HW "\nadd x21, x21, #64\nadd x22, x22, #" W "\ncmp x22, x9\nb.lt 10b\n" \
    MATRIX_END : : [job] "r"(address) : "memory", "cc", MATRIX_ALL_NUMBERS, MATRIX_ALL_VECTORS)

// Rows change places, two at a time: x3 points to pairs of places, and x9 says how many there are.
#define MATRIX_EXCHANGE(T, L, H, W2, W4) __asm__ volatile( \
    MATRIX_BEGIN MATRIX_READ_JOB \
    "10: ldp x16, x17, [x3], #16\nadd x16, x0, x16, lsl #" H "\nadd x17, x0, x17, lsl #" H "\nmov x25, x10\nmov x20, #" W4 "\n" \
    "20: whilelt pn8." T ", xzr, x25, vlx4\nsub x21, x25, x20\nwhilelt pn9." T ", xzr, x21, vlx4\n" \
    "ld1" L " {z0." T "-z3." T "}, pn8/z, [x16]\nld1" L " {z4." T "-z7." T "}, pn9/z, [x16, #4, mul vl]\nld1" L " {z16." T "-z19." T "}, pn8/z, [x17]\nld1" L " {z20." T "-z23." T "}, pn9/z, [x17, #4, mul vl]\n" \
    "st1" L " {z16." T "-z19." T "}, pn8, [x16]\nst1" L " {z20." T "-z23." T "}, pn9, [x16, #4, mul vl]\nst1" L " {z0." T "-z3." T "}, pn8, [x17]\nst1" L " {z4." T "-z7." T "}, pn9, [x17, #4, mul vl]\n" \
    "add x16, x16, #512\nadd x17, x17, #512\nsubs x25, x25, #" W2 "\nb.gt 20b\nsubs x9, x9, #1\nb.ne 10b\n" \
    MATRIX_END : : [job] "r"(address) : "memory", "cc", MATRIX_ALL_NUMBERS, MATRIX_ALL_VECTORS)

// Numbers times rows. Sixteen vectors of sums at once, and each row adds something to all of them. That is as much as the cache can deliver.
//
// The core has most likely just made the numbers, so they are in its own cache. If the unit asked for them there, it would stand still for each line of them. So the core reads them, and sends them along with what is to be done.
#define MATRIX_ON_ROWS(OP, M, T, H, N) \
    OP " " M "." T "[w8, 0, vgx4], {z16." T "-z19." T "}" N "\n" OP " " M "." T "[w8, 1, vgx4], {z20." T "-z23." T "}" N "\n" \
    OP " " M "." T "[w8, 2, vgx4], {z24." T "-z27." T "}" N "\n" OP " " M "." T "[w8, 3, vgx4], {z28." T "-z31." T "}" N "\n"
#define MATRIX_ROW_16(OP, T, Z, at) \
    OP " {z16." T "-z19." T "}, pn8" Z ", [" at "]\n" OP " {z20." T "-z23." T "}, pn9" Z ", [" at ", #4, mul vl]\n" OP " {z24." T "-z27." T "}, pn10" Z ", [" at ", #8, mul vl]\n" OP " {z28." T "-z31." T "}, pn11" Z ", [" at ", #12, mul vl]\n"
#define MATRIX_SUMS(OP, T, L, H, W4, W16, ONE) __asm__ volatile( \
    MATRIX_BEGIN MATRIX_READ_JOB "ptrue p0." T "\nmov w8, #0\nmov x20, #" W4 "\n" \
    "10: whilelt pn8." T ", xzr, x10, vlx4\nsub x21, x10, x20\nwhilelt pn9." T ", xzr, x21, vlx4\nsub x21, x21, x20\nwhilelt pn10." T ", xzr, x21, vlx4\nsub x21, x21, x20\nwhilelt pn11." T ", xzr, x21, vlx4\n" \
    "zero {za}\ntbnz x26, #0, 11f\n" MATRIX_ROW_16("ld1" L, T, "/z", "x6") MATRIX_ON_ROWS("fadd", "za", T, H, "") \
    "11: mov x16, x0\nmov x17, x3\nmov x25, x9\n" \
    "20: ldr " ONE "21, [x17], #(1 << " H ")\ndup z0." T ", " ONE "21\n" MATRIX_ROW_16("ld1" L, T, "/z", "x16") "add x16, x16, x1, lsl #" H "\n" \
    MATRIX_ON_ROWS(OP, "za", T, H, ", z0." T) "subs x25, x25, #1\nb.ne 20b\n" \
    "mova {z16.d-z19.d}, za.d[w8, 0, vgx4]\nmova {z20.d-z23.d}, za.d[w8, 1, vgx4]\nmova {z24.d-z27.d}, za.d[w8, 2, vgx4]\nmova {z28.d-z31.d}, za.d[w8, 3, vgx4]\n" \
    MATRIX_ROW_16("st1" L, T, "", "x6") "add x0, x0, #1024\nadd x6, x6, #1024\nsubs x10, x10, #" W16 "\nb.gt 10b\n" \
    MATRIX_END : : [job] "r"(address) : "memory", "cc", MATRIX_ALL_NUMBERS, MATRIX_ALL_VECTORS)

// Rows times numbers, eight rows at a time. Each has four vectors of sums, which are added to one in the end. What is written are 16 bytes for the first two or four rows, 16 for the same ones again, and so on up to 64: the core
// adds these up, as it can wait for all of them at once. Where there is no row, the last one is read again, and nobody looks at its sums.
#define MATRIX_ROW_AFTER(x, before, H, count) "add " x ", " before ", x1, lsl #" H "\ncmp x9, #" count "\ncsel " x ", " x ", " before ", ge\n"
#define MATRIX_ADD_UP(w, I, Z, T) "mova {z0.d-z3.d}, za.d[" w ", " I ", vgx4]\nfadd z0." T ", z0." T ", z1." T "\nfadd z2." T ", z2." T ", z3." T "\nfadd " Z "." T ", z0." T ", z2." T "\n"
#define MATRIX_TIMES(w, I, z, T) "fmla za." T "[" w ", " I ", vgx4], {" z "}, {z0." T "-z3." T "}\n"
#define MATRIX_DOTS(T, L, H, W4, PAIRS) __asm__ volatile( \
    MATRIX_BEGIN MATRIX_READ_JOB "ptrue p0." T "\nptrue pn9." T "\nmov w8, #0\nmov w11, #8\n" \
    "10: zero {za}\nmov x20, x0\n" \
    MATRIX_ROW_AFTER("x21", "x20", H, "2") MATRIX_ROW_AFTER("x22", "x21", H, "3") MATRIX_ROW_AFTER("x23", "x22", H, "4") MATRIX_ROW_AFTER("x24", "x23", H, "5") \
    MATRIX_ROW_AFTER("x25", "x24", H, "6") MATRIX_ROW_AFTER("x26", "x25", H, "7") MATRIX_ROW_AFTER("x27", "x26", H, "8") \
    "mov x17, x3\nmov x28, x10\n" \
    "20: whilelt pn8." T ", xzr, x28, vlx4\nld1" L " {z0." T "-z3." T "}, pn8/z, [x17]\nadd x17, x17, #256\n" \
    "ld1" L " {z4." T "-z7." T "}, pn8/z, [x20]\nld1" L " {z8." T "-z11." T "}, pn8/z, [x21]\nld1" L " {z12." T "-z15." T "}, pn8/z, [x22]\nld1" L " {z16." T "-z19." T "}, pn8/z, [x23]\n" \
    "ld1" L " {z20." T "-z23." T "}, pn8/z, [x24]\nld1" L " {z24." T "-z27." T "}, pn8/z, [x25]\nld1" L " {z28." T "-z31." T "}, pn8/z, [x26]\n" \
    MATRIX_TIMES("w8", "0", "z4." T "-z7." T, T) MATRIX_TIMES("w11", "1", "z8." T "-z11." T, T) MATRIX_TIMES("w8", "2", "z12." T "-z15." T, T) MATRIX_TIMES("w11", "3", "z16." T "-z19." T, T) \
    "ld1" L " {z4." T "-z7." T "}, pn8/z, [x27]\n" \
    MATRIX_TIMES("w8", "4", "z20." T "-z23." T, T) MATRIX_TIMES("w11", "5", "z24." T "-z27." T, T) MATRIX_TIMES("w8", "6", "z28." T "-z31." T, T) MATRIX_TIMES("w11", "7", "z4." T "-z7." T, T) \
    "add x20, x20, #256\nadd x21, x21, #256\nadd x22, x22, #256\nadd x23, x23, #256\nadd x24, x24, #256\nadd x25, x25, #256\nadd x26, x26, #256\nadd x27, x27, #256\n" \
    "subs x28, x28, #" W4 "\nb.gt 20b\n" \
    MATRIX_ADD_UP("w8", "0", "z16", T) MATRIX_ADD_UP("w11", "1", "z17", T) MATRIX_ADD_UP("w8", "2", "z18", T) MATRIX_ADD_UP("w11", "3", "z19", T) \
    MATRIX_ADD_UP("w8", "4", "z20", T) MATRIX_ADD_UP("w11", "5", "z21", T) MATRIX_ADD_UP("w8", "6", "z22", T) MATRIX_ADD_UP("w11", "7", "z23", T) \
    "faddp z16." T ", p0/m, z16." T ", z17." T "\nfaddp z18." T ", p0/m, z18." T ", z19." T "\nfaddp z20." T ", p0/m, z20." T ", z21." T "\nfaddp z22." T ", p0/m, z22." T ", z23." T "\n" \
    PAIRS "add x0, x0, x1, lsl #(" H " + 3)\nsubs x9, x9, #8\nb.gt 10b\n" \
    MATRIX_END : : [job] "r"(address) : "memory", "cc", MATRIX_ALL_NUMBERS, MATRIX_ALL_VECTORS)
#define MATRIX_PAIRS_FLOAT \
    "trn1 z0.d, z16.d, z18.d\ntrn2 z1.d, z16.d, z18.d\ntrn1 z2.d, z20.d, z22.d\ntrn2 z3.d, z20.d, z22.d\nfadd z0.s, z0.s, z1.s\nfadd z1.s, z2.s, z3.s\nst1w {z0.s-z1.s}, pn9, [x6]\nadd x6, x6, #128\n"
#define MATRIX_PAIRS_DOUBLE "mov z17.d, z18.d\nmov z18.d, z20.d\nmov z19.d, z22.d\nst1d {z16.d-z19.d}, pn9, [x6]\nadd x6, x6, #256\n"

/// Whether `steps` rows of `groups` of numbers end before `count`. None of them is so large that the products overflow: each is smaller than `count`, or there is only one.
static inline bool matrix_fits(long count, long at, long width, long wide, long step, long group, long steps) {
    if (at < 0 || width <= 0 || steps <= 0 || step < 0 || group < 0) { return false; }
    const long groups = (width - 1) / wide, last = width - groups * wide;
    long there, more;
    return !__builtin_mul_overflow(groups, group, &there) && !__builtin_mul_overflow(steps - 1, step, &more) && !__builtin_add_overflow(there, more, &there)
        && !__builtin_add_overflow(there, at + last, &there) && there <= count;
}

// The functions, for both kinds of numbers. Each says `false` if it did nothing, because somebody above uses the unit. What doesn't fit ends the program, as it does in Swift.
#ifdef MATRIX_APPLE
#define MATRIX_JOB(a, b, c) struct matrix_job job = { a, b, c, w.rows, w.columns, w.steps, w.left_step, w.left_group, w.right_step, w.right_group, w.stride, (w.is_fresh ? 1 : 0) | (w.is_upper ? 2 : 0) }; const struct matrix_job *__unsafe_indexable address = &job
#define MATRIX_FUNCTIONS(type, W, ROWS, PRODUCT, PRODUCT_MINUS, TURN, TURN_OVER, EXCHANGE, SUMS, SUMS_MINUS, DOTS) \
    static inline void matrix_sme_##type##_run(const type *__unsafe_indexable _Nonnull a, const type *__unsafe_indexable _Nonnull b, type *__unsafe_indexable _Nonnull c, struct matrix_work w) { \
        MATRIX_JOB(a, b, c); if (w.is_minus) { PRODUCT_MINUS; } else { PRODUCT; } } \
    /** Adds the product of two matrices: each step takes a row of the left one and a row of the right one, and every number of the first gives one row of the result. */ \
    static inline bool matrix_sme_##type##_product(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, const type *_Nonnull __counted_by(rights) right __noescape, long rights, \
                                                   type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { \
        if (matrix_sme_is_taken()) { return false; } \
        if (!matrix_fits(lefts, 0, w.rows, W, w.left_step, w.left_group, w.steps) || !matrix_fits(rights, 0, w.columns, 4 * W, w.right_step, w.right_group, w.steps) \
            || !matrix_fits(room, 0, w.columns, w.columns, w.stride, 0, w.rows)) { __builtin_trap(); } \
        matrix_sme_##type##_run(left, right, out, w); \
        return true; } \
    /** The same for a right one that is in the same memory as the result, and a left one that may be: then there are no lefts. */ \
    static inline bool matrix_sme_##type##_product_within(type *_Nonnull __counted_by(room) all __noescape, long room, long left, long right, long out, struct matrix_work w) { \
        if (matrix_sme_is_taken()) { return false; } \
        if (!matrix_fits(room, left, w.rows, W, w.left_step, w.left_group, w.steps) || !matrix_fits(room, right, w.columns, 4 * W, w.right_step, w.right_group, w.steps) \
            || !matrix_fits(room, out, w.columns, w.columns, w.stride, 0, w.rows)) { __builtin_trap(); } \
        type *__unsafe_indexable a = all; \
        matrix_sme_##type##_run(a + left, a + right, a + out, w); \
        return true; } \
    static inline bool matrix_sme_##type##_product_beside(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, type *_Nonnull __counted_by(room) all __noescape, long room, \
                                                          long right, long out, struct matrix_work w) { \
        if (matrix_sme_is_taken()) { return false; } \
        if (!matrix_fits(lefts, 0, w.rows, W, w.left_step, w.left_group, w.steps) || !matrix_fits(room, right, w.columns, 4 * W, w.right_step, w.right_group, w.steps) \
            || !matrix_fits(room, out, w.columns, w.columns, w.stride, 0, w.rows)) { __builtin_trap(); } \
        type *__unsafe_indexable a = all; \
        matrix_sme_##type##_run(left, a + right, a + out, w); \
        return true; } \
    /** Writes the columns of `rows` rows, `left_step` apart, as rows: `stride` apart, and after W numbers of each goes on `right_group` further. */ \
    static inline bool matrix_sme_##type##_turn(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { \
        if (matrix_sme_is_taken()) { return false; } \
        if (!matrix_fits(lefts, 0, w.columns, w.columns, w.left_step, 0, w.rows) || !matrix_fits(room, 0, w.rows, W, w.stride, w.right_group, w.columns)) { __builtin_trap(); } \
        MATRIX_JOB(left, NULL, out); TURN; \
        return true; } \
    /** The same for two parts of one matrix that have nothing in common. */ \
    static inline bool matrix_sme_##type##_turn_within(type *_Nonnull __counted_by(room) all __noescape, long room, long left, long out, struct matrix_work w) { \
        if (matrix_sme_is_taken()) { return false; } \
        if (!matrix_fits(room, left, w.columns, w.columns, w.left_step, 0, w.rows) || !matrix_fits(room, out, w.rows, W, w.stride, w.right_group, w.columns)) { __builtin_trap(); } \
        type *__unsafe_indexable a = all; \
        MATRIX_JOB(a + left, NULL, a + out); TURN; \
        return true; } \
    /** Makes rows of the columns of a square in its own place. Only for whole multiples of W rows. */ \
    static inline bool matrix_sme_##type##_turn_over(type *_Nonnull __counted_by(room) all __noescape, long room, long at, long rows, long stride) { \
        if (matrix_sme_is_taken()) { return false; } \
        if (rows % W != 0 || !matrix_fits(room, at, rows, rows, stride, 0, rows)) { __builtin_trap(); } \
        struct matrix_work w = { rows, rows, 1, stride, 0, 0, 0, stride, false, false, false }; \
        type *__unsafe_indexable a = all; \
        MATRIX_JOB(a + at, NULL, NULL); TURN_OVER; \
        return true; } \
    /** Exchanges `columns` numbers from two places, for each pair of them. */ \
    static inline bool matrix_sme_##type##_exchange(type *_Nonnull __counted_by(room) all __noescape, long room, const long *_Nonnull __counted_by(count) places __noescape, long count, long columns) { \
        if (matrix_sme_is_taken()) { return false; } \
        if (count <= 0 || count % 2 != 0 || columns <= 0 || columns > room) { __builtin_trap(); } \
        for (long i = 0; i < count; i += 1) { if (places[i] < 0 || places[i] > room - columns) { __builtin_trap(); } } \
        struct matrix_work w = { count / 2, columns, 1, 0, 0, 0, 0, 0, false, false, false }; \
        type *__unsafe_indexable a = all; \
        MATRIX_JOB(a, places, NULL); EXCHANGE; \
        return true; } \
    /** Adds up rows, `left_step` apart, after each is multiplied by one of the numbers. */ \
    static inline bool matrix_sme_##type##_sums(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, const type *_Nonnull __counted_by(count) numbers __noescape, long count, \
                                                type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { \
        if (matrix_sme_is_taken()) { return false; } \
        if (!matrix_fits(lefts, 0, w.columns, w.columns, w.left_step, 0, w.rows) || w.rows > count || w.columns > room) { __builtin_trap(); } \
        MATRIX_JOB(left, numbers, out); if (w.is_minus) { SUMS_MINUS; } else { SUMS; } \
        return true; } \
    /** For each row the sum of its products with the numbers, in four parts: see above. */ \
    static inline bool matrix_sme_##type##_dots(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, const type *_Nonnull __counted_by(count) numbers __noescape, long count, \
                                                type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { \
        if (matrix_sme_is_taken()) { return false; } \
        if (!matrix_fits(lefts, 0, w.columns, w.columns, w.left_step, 0, w.rows) || w.columns > count || (w.rows + 7) / 8 * 8 * ROWS > room) { __builtin_trap(); } \
        MATRIX_JOB(left, numbers, out); DOTS; \
        return true; }
#else
#define MATRIX_FUNCTIONS(type, W, ROWS, PRODUCT, PRODUCT_MINUS, TURN, TURN_OVER, EXCHANGE, SUMS, SUMS_MINUS, DOTS) \
    static inline bool matrix_sme_##type##_product(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, const type *_Nonnull __counted_by(rights) right __noescape, long rights, \
                                                   type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { return false; } \
    static inline bool matrix_sme_##type##_product_within(type *_Nonnull __counted_by(room) all __noescape, long room, long left, long right, long out, struct matrix_work w) { return false; } \
    static inline bool matrix_sme_##type##_product_beside(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, type *_Nonnull __counted_by(room) all __noescape, long room, \
                                                          long right, long out, struct matrix_work w) { return false; } \
    static inline bool matrix_sme_##type##_turn(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { return false; } \
    static inline bool matrix_sme_##type##_turn_within(type *_Nonnull __counted_by(room) all __noescape, long room, long left, long out, struct matrix_work w) { return false; } \
    static inline bool matrix_sme_##type##_turn_over(type *_Nonnull __counted_by(room) all __noescape, long room, long at, long rows, long stride) { return false; } \
    static inline bool matrix_sme_##type##_exchange(type *_Nonnull __counted_by(room) all __noescape, long room, const long *_Nonnull __counted_by(count) places __noescape, long count, long columns) { return false; } \
    static inline bool matrix_sme_##type##_sums(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, const type *_Nonnull __counted_by(count) numbers __noescape, long count, \
                                                type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { return false; } \
    static inline bool matrix_sme_##type##_dots(const type *_Nonnull __counted_by(lefts) left __noescape, long lefts, const type *_Nonnull __counted_by(count) numbers __noescape, long count, \
                                                type *_Nonnull __counted_by(room) out __noescape, long room, struct matrix_work w) { return false; }
#endif

MATRIX_FUNCTIONS(float, 16, 4, MATRIX_PRODUCT("fmopa", "s", "w", "2", "16", "32", "64", "6"), MATRIX_PRODUCT("fmops", "s", "w", "2", "16", "32", "64", "6"), MATRIX_TURN("s", "w", "2", "16", "64", "6"),
                 MATRIX_TURN_OVER("s", "w", "2", "16", "6"), MATRIX_EXCHANGE("s", "w", "2", "128", "64"),
                 MATRIX_SUMS("fmla", "s", "w", "2", "64", "256", "w"), MATRIX_SUMS("fmls", "s", "w", "2", "64", "256", "w"), MATRIX_DOTS("s", "w", "2", "64", MATRIX_PAIRS_FLOAT))
MATRIX_FUNCTIONS(double, 8, 4, MATRIX_PRODUCT("fmopa", "d", "d", "3", "8", "16", "32", "6"), MATRIX_PRODUCT("fmops", "d", "d", "3", "8", "16", "32", "6"), MATRIX_TURN("d", "d", "3", "8", "32", "6"),
                 MATRIX_TURN_OVER("d", "d", "3", "8", "6"), MATRIX_EXCHANGE("d", "d", "3", "64", "32"),
                 MATRIX_SUMS("fmla", "d", "d", "3", "32", "128", "x"), MATRIX_SUMS("fmls", "d", "d", "3", "32", "128", "x"), MATRIX_DOTS("d", "d", "3", "32", MATRIX_PAIRS_DOUBLE))

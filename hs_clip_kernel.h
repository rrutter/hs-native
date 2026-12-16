/* The visibility-culling job's hot kernel by hand: its functions 0x5518 and 0x53E0
 * (60% of the job's 242,000 SPU instructions; docs/perf_backlog.md 12-07).
 *
 * 0x5518(planes, a, b): a segment against a frustum of six planes. For each plane it
 * computes where the line  P + t*E  (P = [a], E = [b], half-width R = [a+0x10]) enters
 * and leaves the slab  |N.x + d| <= R,  keeps the t values that are not negative (at
 * most twelve), and then asks 0x53E0 for each of them whether the point  P + t*E  is
 * inside all six planes pushed out by 1.1*R. Result: 4 if any is, else 0.
 *
 * What is the same as the lifted code: every float operation, on the same operands, in
 * the same order, through the same helpers (spu_fm / spu_fma / spu_fnms / spu_frest /
 * spu_fi / ...), so every value that decides a branch or reaches the result has the
 * same bits. What is different: the data movement. The lifted code builds each vector
 * with shufb inserts through its stack frame, keeps the t list in that frame, and
 * 0x53E0 turns the same six planes from rows into columns again for every point (about
 * 1,000 times a job); here the columns are built once per call, with plain word moves.
 *
 * It leaves behind what the SPU ABI lets a caller use: the result in $3, the link
 * register saved at 0x10($sp) as the function's first store does, the callee-saved
 * registers and the stack pointer untouched. It does not set the scratch registers (none
 * is read before it is written after this call: checked over the whole tree, 12-15). So
 * the check for a tree that uses it is at the job's interface (HS_CLIP_NATIVE=4), not on
 * every register.
 *
 * Its stack frame (224 bytes below $sp) it DOES leave as the lifted function leaves it,
 * byte for byte: $80-$86 saved at -0x10..-0x70($sp), the back chain at -0xE0($sp), the t
 * list word by word from 0x40 of the new frame, and, when there was a t, 1.1*R in word 0
 * of 0x30 and the last point at 0x20 of the new frame. (Until 12-15 it left the frame
 * alone, "dead after the return"; nothing reads it, but now the stack is the lifted one's
 * too.) The chapter-5 mismatch of 12-15 (1.0 where the lifted job leaves 5,000,000) was
 * NOT this kernel: the tree without it differs the same way. Its cause, an object box
 * holding SPU-only numbers (NaN on the host), is in port/ext/hs_clip_exact.c.
 * HS_CLIP_KCHECK=1 checks result and frame on every call (port/ext/hs_jobnt.c).
 *
 * Preconditions, tested per call (hs_clip_5518_ok); when one fails the tree runs the
 * function's own translated code instead:
 *   - the stack pointer is 16-byte aligned (the lifted code's word inserts depend on it);
 *   - the module's two shuffle constants at LS 0x76C0 / 0x76D0 are the ones this code
 *     was written from (interleave low / interleave high);
 *   - the three arguments do not point into the frame the function would use.
 * The module's reciprocal (frest + fi) is computed twice per plane on the same
 * input in the lifted code; here once (the same helper on the same bits gives the same
 * bits). The lifted loop over the t values reads P, E and R again from local store
 * each round; they cannot have changed (see the third precondition), so here they are
 * read once.
 *
 * Included by the generated tree (spu_native_tree_jm.py --fast 5518=HS_CLIP_5518_FAST
 * --include hs_clip_kernel.h); HS_CLIP_5518_FAST() is written in the tree's own names
 * (ls, r_0, r_1, r_3, r_4, r_5, NT_WR): 1 = the call is done, 0 = run the translated
 * function. */
#ifndef HS_CLIP_KERNEL_H
#define HS_CLIP_KERNEL_H

#include "spu_helpers.h"
#include <string.h>

static inline u128 hs_ck_rd(const uint8_t* ls, uint32_t a)
{
    u128 v; uint32_t w[4];
    a &= 0x3FFF0u;
    memcpy(w, ls + a, 16);
    for (int i = 0; i < 4; i++) v._u32[i] = __builtin_bswap32(w[i]);
    return v;
}
static inline void hs_ck_wr(uint8_t* ls, uint32_t a, u128 v)
{
    uint32_t w[4];
    a &= 0x3FFF0u;
    for (int i = 0; i < 4; i++) w[i] = __builtin_bswap32(v._u32[i]);
    memcpy(ls + a, w, 16);
}
static inline void hs_ck_wr32(uint8_t* ls, uint32_t a, uint32_t x)
{
    x = __builtin_bswap32(x);
    memcpy(ls + (a & 0x3FFFCu), &x, 4);
}
static inline u128 hs_ck_splat(uint32_t x) { u128 v; v._u32[0] = v._u32[1] = v._u32[2] = v._u32[3] = x; return v; }
static inline u128 hs_ck_set(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{ u128 v; v._u32[0] = a; v._u32[1] = b; v._u32[2] = c; v._u32[3] = d; return v; }

extern unsigned long long hs_jobnt_fast_miss;   /* port/ext/hs_jobnt.c: calls a precondition sent to the translated code */
extern int hs_clip_kframe_off;                  /* HS_CLIP_KFRAME=0 (test tool): the frame is not written, as before 12-15; =2 poisoned */

/* A 64-bit hash of guest bytes, eight at a time (FNV-style multiply, xorshift). Checks that local store
 * holds the constants this code expects, without carrying a copy of them here. */
static inline uint64_t hs_ck_hash(const uint8_t* p, unsigned n)
{
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned i = 0; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 0x100000001b3ull; h ^= h >> 29; }
    return h;
}

#define HS_CK_5518_FRAME 224u

static inline int hs_clip_5518_ok(const uint8_t* ls, u128 r1, u128 r3, u128 r4, u128 r5)
{
    const uint32_t sp = r1._u32[0], lo = sp - HS_CK_5518_FRAME;
    const uint32_t pl = r3._u32[0], pa = r4._u32[0], pb = r5._u32[0];
    if ((sp & 15u) || sp < 0x8000u || sp > 0x3FFE0u) return 0;
    /* each argument's quadwords lie wholly below the frame or at / above the caller's $sp */
    if (!(pl + 0xC0u <= lo || (pl & ~15u) >= sp) || pl > 0x3FF00u) return 0;
    if (!(pa + 0x20u <= lo || (pa & ~15u) >= sp) || pa > 0x3FF00u) return 0;
    if (!(pb + 0x10u <= lo || (pb & ~15u) >= sp) || pb > 0x3FF00u) return 0;
    return hs_ck_hash(ls + 0x76C0, 32) == 0x8c50801680268bd9ull;   /* the job's interleave masks at 0x76C0 */
}

/* 0x53E0 with the planes already in columns: 4 = the point is inside all six */
typedef struct { u128 X, Y, Z, D, X2, Y2, Z2, D2; } hs_ck_planes;

static inline void hs_ck_columns(const uint8_t* ls, uint32_t pl, hs_ck_planes* c)
{
    const u128 P0 = hs_ck_rd(ls, pl + 0x00), P1 = hs_ck_rd(ls, pl + 0x10), P2 = hs_ck_rd(ls, pl + 0x20), P3 = hs_ck_rd(ls, pl + 0x30);
    const u128 P4 = hs_ck_rd(ls, pl + 0x40), P5 = hs_ck_rd(ls, pl + 0x50), P6 = hs_ck_rd(ls, pl + 0x60), P7 = hs_ck_rd(ls, pl + 0x70);
    const u128 P8 = hs_ck_rd(ls, pl + 0x80), P9 = hs_ck_rd(ls, pl + 0x90), P10 = hs_ck_rd(ls, pl + 0xA0), P11 = hs_ck_rd(ls, pl + 0xB0);
    c->X = hs_ck_set(P0._u32[0], P2._u32[0], P4._u32[0], P6._u32[0]);
    c->Y = hs_ck_set(P0._u32[1], P2._u32[1], P4._u32[1], P6._u32[1]);
    c->Z = hs_ck_set(P0._u32[2], P2._u32[2], P4._u32[2], P6._u32[2]);
    c->D = hs_ck_set(P1._u32[0], P3._u32[0], P5._u32[0], P7._u32[0]);
    /* planes 4 and 5 sit in lanes 0 and 1; lanes 2 and 3 are not looked at (andi 12) */
    c->X2 = hs_ck_set(P8._u32[0], P10._u32[0], 0, 0);
    c->Y2 = hs_ck_set(P8._u32[1], P10._u32[1], 0, 0);
    c->Z2 = hs_ck_set(P8._u32[2], P10._u32[2], 0, 0);
    c->D2 = hs_ck_set(P9._u32[0], P11._u32[0], 0, 0);
}

static inline uint32_t hs_ck_inside(const hs_ck_planes* c, u128 pt, uint32_t s_bits)
{
    const u128 zero = spu_il(0);
    const u128 xs = hs_ck_splat(pt._u32[0]), ys = hs_ck_splat(pt._u32[1]), zs = hs_ck_splat(pt._u32[2]);
    const u128 ss = hs_ck_splat(s_bits);
    u128 r6, r8, r5, r4, r2, r7;
    r6 = spu_fm(c->Y, ys);
    r8 = spu_fma(c->X, xs, r6);
    r5 = spu_fma(c->Z, zs, r8);
    r4 = spu_fa(c->D, ss);
    r4 = spu_fa(r5, r4);
    r2 = spu_fcgt(r4, zero);
    if ((r2._u32[0] & r2._u32[1] & r2._u32[2] & r2._u32[3] & 1u) == 0) return 0;   /* gb != 15 */
    r4 = spu_fm(c->Y2, ys);
    r7 = spu_fa(c->D2, ss);
    r5 = spu_fma(c->X2, xs, r4);
    r2 = spu_fma(c->Z2, zs, r5);
    r2 = spu_fa(r2, r7);
    r2 = spu_fcgt(r2, zero);
    return (r2._u32[0] & r2._u32[1] & 1u) ? 4u : 0u;                               /* (gb & 12) == 12 */
}

static inline u128 hs_clip_5518(uint8_t* ls, u128 a1, u128 a3, u128 a4, u128 a5,
                                u128 s80, u128 s81, u128 s82, u128 s83, u128 s84, u128 s85, u128 s86)
{
    const uint32_t pl = a3._u32[0], pa = a4._u32[0], pb = a5._u32[0];
    /* the frame as the lifted function leaves it (see "Its stack frame" above): the saved
     * registers and the back chain; the t list and the last point follow below */
    const uint32_t sp = a1._u32[0], fr = sp - HS_CK_5518_FRAME;
    if (__builtin_expect(hs_clip_kframe_off == 2, 0))      /* HS_CLIP_KFRAME=2 (test tool): a marked poison in every frame word */
        for (uint32_t o = 0; o < HS_CK_5518_FRAME; o += 4) hs_ck_wr32(ls, fr + o, 0x4BAD0000u | o);
    if (__builtin_expect(!hs_clip_kframe_off, 1)) {
        hs_ck_wr(ls, sp - 0x10, s80); hs_ck_wr(ls, sp - 0x20, s81); hs_ck_wr(ls, sp - 0x30, s82); hs_ck_wr(ls, sp - 0x40, s83);
        hs_ck_wr(ls, sp - 0x50, s84); hs_ck_wr(ls, sp - 0x60, s85); hs_ck_wr(ls, sp - 0x70, s86); hs_ck_wr(ls, fr, a1);
    }
    const u128 zero = spu_il(0);
    const u128 r16 = hs_ck_rd(ls, pb);            /* E */
    const u128 r17 = hs_ck_rd(ls, pa);            /* P */
    const u128 r11 = hs_ck_rd(ls, pa + 0x10);     /* R */
    /* (Ex, Ey, Ez, -) and (Px, Py, Pz, -): only lane 0 of the dot products is used (the
     * lifted code leaves whatever its register held in lane 3) */
    const u128 r14 = hs_ck_set(r16._u32[0], r16._u32[1], r16._u32[2], 0);
    const u128 r13 = hs_ck_set(r17._u32[0], r17._u32[1], r17._u32[2], 0x3F800000u);
    const u128 r23 = spu_xor(r11, spu_ilhu(0x8000));
    const u128 r21 = spu_rotqbyi(r14, 4), r20 = spu_rotqbyi(r13, 4);
    const u128 r19 = spu_rotqbyi(r13, 8), r18 = spu_rotqbyi(r14, 8);
    uint32_t t[12];
    uint32_t n = 0;
    for (uint32_t off = 0; off != 192; off += 32) {
        u128 r3 = hs_ck_rd(ls, pl + off);
        const u128 r6d = hs_ck_rd(ls, ((pl + off) & 0x3FFFFu) + 0x10);
        u128 r9 = hs_ck_splat(0x749DC5ADu);
        u128 r7 = zero;
        u128 r5 = spu_fm(r3, r14);
        u128 r4 = spu_rotqbyi(r3, 4);
        u128 r2 = spu_fm(r3, r13);
        r3 = spu_rotqbyi(r3, 8);
        r2 = spu_fma(r4, r20, r2);
        r4 = spu_fma(r4, r21, r5);
        r2 = spu_fma(r3, r19, r2);
        r3 = spu_fma(r3, r18, r4);
        r2 = hs_ck_splat(r2._u32[0]);
        r3 = hs_ck_splat(r3._u32[0]);
        r5 = spu_fa(r2, r6d);
        r4 = r3;
        r2 = spu_fceq(r4, zero);
        if (r2._u32[0] != 0) {
            /* parallel to the plane */
            r2 = spu_fcgt(r5, r11);
            if (r2._u32[0] != 0) continue;
            t[n++] = r7._u32[0];
        } else {
            u128 r6;
            const u128 y = spu_fi(r4, spu_frest(r4));
            r2 = spu_fs(r23, r5);
            r3 = spu_fs(r11, r5);
            r6 = spu_fm(r2, y);
            r7 = spu_fnms(r6, r4, r2);
            r7 = spu_fma(r7, y, r6);
            r5 = spu_fm(r3, y);
            r3 = spu_fnms(r5, r4, r3);
            r3 = spu_fma(r3, y, r5);
            r5 = r7;
            r2 = spu_fcgt(r7, r3);
            r4 = spu_ceqi(r2, 0);
            r7 = spu_selb(r3, r7, r4);
            r9 = spu_selb(r5, r3, r4);
            r2 = spu_fcgt(zero, r7);
            if (r2._u32[0] == 0) t[n++] = r7._u32[0];
        }
        r2 = spu_fcgt(zero, r9);
        if (r2._u32[0] != 0) continue;
        t[n++] = r9._u32[0];
    }
    uint32_t res = 0;
    if (n) {
        hs_ck_planes c;
        hs_ck_columns(ls, pl, &c);
        const u128 r7 = spu_fm(r11, hs_ck_splat(0x3F8CCCCCu));
        u128 pt = r7;
        for (uint32_t i = 0; i < n; i++) {
            pt = spu_fma(r16, hs_ck_splat(t[i]), r17);
            res |= hs_ck_inside(&c, pt, r7._u32[0]);
        }
        if (__builtin_expect(!hs_clip_kframe_off, 1)) {
            hs_ck_wr32(ls, fr + 0x30, r7._u32[0]);     /* 1.1*R inserted into word 0 of 0x30($sp) */
            hs_ck_wr(ls, fr + 0x20, pt);               /* the last point, all four words */
        }
    }
    if (__builtin_expect(!hs_clip_kframe_off, 1))
        for (uint32_t i = 0; i < n; i++) hs_ck_wr32(ls, fr + 0x40 + 4 * i, t[i]);   /* the t list at 0x40($sp), word by word */
    return hs_ck_splat(res);
}

/* The shadow-cascade setup 0x4088 (port/ext/hs_clip_exact.c): the tree's call site asks
 * hs_clip_casc_need and, when the cascade ranges are degenerate, has the function run with
 * exact SPU floats instead of its own copy (scripts/spu_native_tree_jm.py --pre). */
int hs_clip_casc_need(const uint8_t* ls, uint32_t in);
void hs_clip_casc_exact(spu_context* ctx);
#ifdef HS_CLIP_TREE_EXACT      /* the exact twin of the tree (hs_clip_tree_exact.c): its own 0x4088 is exact already */
#  define hs_clip_casc_need(ls, in) 0
#endif

/* the call site, in the generated tree's names; the function's first store (its link
 * register into the caller's frame) is kept because that frame is live */
/* HS_CLIP_KCHECK=1 (test tool, port/ext/hs_jobnt.c): every kernel call is checked against the
 * lifted 0x5518 on the same input: the result and the function's whole stack frame */
extern int hs_clip_kcheck;
u128 hs_clip_5518_kcheck(spu_context* ctx, u128 r0, u128 r1, u128 r3, u128 r4, u128 r5,
                         u128 s80, u128 s81, u128 s82, u128 s83, u128 s84, u128 s85, u128 s86);
#define HS_CLIP_5518_FAST()     (hs_clip_5518_ok(ls, r_1, r_3, r_4, r_5) ? (NT_WR(r_1._u32[0] + 0x10, r_0), \
    r_3 = __builtin_expect(hs_clip_kcheck, 0) ? hs_clip_5518_kcheck(ctx, r_0, r_1, r_3, r_4, r_5, r_80, r_81, r_82, r_83, r_84, r_85, r_86) \
                                              : hs_clip_5518(ls, r_1, r_3, r_4, r_5, r_80, r_81, r_82, r_83, r_84, r_85, r_86), 1) \
                                            : (hs_jobnt_fast_miss++, 0))

#endif

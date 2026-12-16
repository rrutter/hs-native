/* Hand-written kernel for the face-animation ("blendshape") job's hottest loop, the
 * loop of 0x5530 (59% of the job's SPU instructions, PC prologue count, 2026-12-09).
 *
 * What the loop does, one iteration: read two packed normals (11:11:10 bits) at
 * A = base + stride * count and A + 4, unpack both to floats, take a double cross
 * product, normalise it (frsqest/frest refined by fi), pack it back to 11:11:10 and
 * store it at A + 4. The loop counter and the count are re-read every iteration.
 *
 * Exactness: every float result is made by the same SDK operations the lifted code
 * uses (spu_helpers.h), in the same order, so the bits are the same:
 *  - the unpack (cuflt, then a divide by 1023 or 511 done as frest + fi + fm + fnms +
 *    fma, then -2.0 for a set sign bit) has 2048 / 1024 possible inputs, so it is a
 *    table made at first use by running exactly those operations;
 *  - the rest is the lifted code's own vector statements, copied one for one (same
 *    helpers, same compile flags), only the bookkeeping between them is gone.
 * Registers: the kernel runs every iteration but the LAST; the native tree then runs
 * that one itself, so every register ends as in the lifted code. Stops (the tree goes
 * on) when an interrupt is pending (the tree's own check), the stack pointer is not
 * 16-byte aligned, or a store would hit a word the loop reads (the count, base and
 * stride words, the quadword at 0x66F0).
 * Checked by HS_BS_NATIVE=2 with HS_BS_NATIVE_KERNEL=1 (byte for byte, every register
 * and the whole local store, against the lifted job). */
#include "spu_context.h"
#include "spu_helpers.h"
#include <stdio.h>
#include <string.h>

extern int hs_jobnt_bs_fast;

static uint32_t g_t11[2048], g_t10[1024];
static int g_tables;
static unsigned long long g_kcalls, g_kiters, g_kbail;   /* no lock: approximate */                 /* 0 none, 1 being built, 2 ready */

static inline u128 splat(uint32_t v) { u128 r; r._u32[0] = r._u32[1] = r._u32[2] = r._u32[3] = v; return r; }

static uint32_t unpack_one(uint32_t v, uint32_t div, uint32_t signbit)
{
    const u128 d = splat(div);
    u128 e = spu_frest(d);
    e = spu_fi(d, e);
    const u128 x = spu_cuflt(splat(v), 155);
    const u128 q = spu_fm(x, e);
    u128 r = spu_fnms(q, d, x);
    r = spu_fma(r, e, q);
    if (v & signbit) r = spu_fs(r, splat(0x40000000u));
    return r._u32[0];
}

static int tables(void)
{
    int s = __atomic_load_n(&g_tables, __ATOMIC_ACQUIRE);
    if (s == 2) return 1;
    int z = 0;
    if (s != 0 || !__atomic_compare_exchange_n(&g_tables, &z, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) return 0;
    for (uint32_t v = 0; v < 2048; v++) g_t11[v] = unpack_one(v, 0x447FC000u, 1024u);
    for (uint32_t v = 0; v < 1024; v++) g_t10[v] = unpack_one(v, 0x43FF8000u, 512u);
    __atomic_store_n(&g_tables, 2, __ATOMIC_RELEASE);
    return 1;
}

/* the SPU word at a (rotqby of the quadword holding a, by a) */
static inline uint32_t rdw(const uint8_t* ls, uint32_t a)
{
    const uint8_t* q = ls + (a & 0x3FFF0u);
    const uint32_t o = a & 15u;
    if ((o & 3u) == 0) { uint32_t w; memcpy(&w, q + o, 4); return __builtin_bswap32(w); }
    return ((uint32_t)q[o] << 24) | ((uint32_t)q[(o + 1) & 15] << 16) | ((uint32_t)q[(o + 2) & 15] << 8) | q[(o + 3) & 15];
}

static inline void unpack(u128* v, uint32_t w)
{
    v->_u32[0] = g_t11[w & 2047u];
    v->_u32[1] = g_t11[(w & 0x3FF800u) >> 11];
    v->_u32[2] = g_t10[w >> 22];
}

/* Called by the tree at the loop's first entry (registers as the prologue left them).
 * Advances *r24 (the counter) and *r6 (the count as last read) past every iteration it
 * did; the tree goes on from the loop head. */
void hs_bs_k5530(spu_context* ctx, uint8_t* ls, u128* r24, u128* r6, u128 r11, u128 r1, u128 r21, u128 r22)
{
    if (!__atomic_load_n(&hs_jobnt_bs_fast, __ATOMIC_RELAXED)) return;
    const unsigned long long kc = __atomic_add_fetch(&g_kcalls, 1, __ATOMIC_RELAXED);
    if (kc == 64 || (kc & 0xFFFu) == 0)
        fprintf(stderr, "[bs-native] loop kernel: calls %llu, iterations %llu (%.0f a call), declined %llu\n", kc,
                g_kiters, kc ? (double)g_kiters / (double)kc : 0.0, g_kbail);
    if ((r1._u32[0] & 15u) || !tables()) { __atomic_add_fetch(&g_kbail, 1, __ATOMIC_RELAXED); return; }
    const uint32_t s = r11._u32[0], cnt_at = (s + 8) & 0x3FFFCu;
    const u128 r_12 = splat(0), r_13 = splat(0x43FF8000u), r_20 = splat(0x447FC000u), r_29 = splat(0x3F800000u),
               r_30 = splat(0x3F000000u), r_31 = splat(0x3F800001u), r_32 = splat(0x44FFE000u);
    uint32_t i = r24->_u32[0], n = r6->_u32[0], did = 0;
    for (;;) {
        if (!(n > i + 1)) break;                           /* the last one is the tree's */
        if (ctx->int_enable && (ctx->event_status & ctx->event_mask)) break;   /* the tree's interrupt check */
        const uint32_t A = rdw(ls, s) + rdw(ls, s + 4) * n;
        const uint32_t dst = (A + 4) & 0x3FFFCu;
        if (dst == cnt_at || dst == ((s & 0x3FFFCu)) || dst == ((s + 4) & 0x3FFFCu) || (dst & ~15u) == 0x66F0u) break;
        /* the two vectors as the lifted code builds them: r_14 (LS 0x66F0) with words 0..2 replaced */
        const u128 r_14 = spu_ls_read128(ctx, 0x66F0u);
        u128 r_7 = r_14, r_2 = r_14, r_3, r_4, r_5, r_6;
        unpack(&r_7, rdw(ls, A));
        unpack(&r_2, rdw(ls, A + 4));
        /* from here the lifted code, statement for statement (L_5768 to the loop tail) */
        r_5 = spu_shufb(r_7, r_7, r21);
        r_4 = spu_shufb(r_7, r_7, r22);
        r_3 = spu_shufb(r_2, r_2, r22);
        r_2 = spu_shufb(r_2, r_2, r21);
        r_3 = spu_fm(r_3, r_5);
        r_2 = spu_fnms(r_2, r_4, r_3);
        r_6 = spu_shufb(r_2, r_2, r21);
        r_2 = spu_shufb(r_2, r_2, r22);
        r_4 = spu_fm(r_4, r_6);
        r_5 = spu_fnms(r_5, r_2, r_4);
        r_7 = r_5;
        r_6 = spu_rotqbyi(r_5, 4);
        r_5 = spu_rotqbyi(r_5, 8);
        r_3 = spu_fm(r_6, r_6);
        r_3 = spu_fma(r_7, r_7, r_3);
        r_3 = spu_fma(r_5, r_5, r_3);
        r_2 = spu_frsqest(r_3);
        r_2 = spu_fi(r_3, r_2);
        r_3 = spu_fm(r_2, r_3);
        r_4 = spu_fm(r_3, r_30);
        r_2 = spu_fnms(r_2, r_3, r_31);
        r_2 = spu_fma(r_2, r_4, r_3);
        r_3 = spu_frest(r_2);
        r_3 = spu_fi(r_2, r_3);
        r_4 = spu_fm(r_29, r_3);
        r_2 = spu_fnms(r_4, r_2, r_29);
        r_2 = spu_fma(r_2, r_3, r_4);
        r_3 = spu_fm(r_2, r_20);
        r_2 = spu_fm(r_2, r_13);
        r_7 = spu_fm(r_7, r_3);
        r_4 = spu_fm(r_6, r_3);
        r_5 = spu_fm(r_5, r_2);
        if (spu_fcgt(r_12, r_7)._u32[0]) r_7 = spu_fa(r_7, r_32);
        if (spu_fcgt(r_12, r_4)._u32[0]) r_4 = spu_fa(r_4, r_32);
        if (spu_fcgt(r_12, r_5)._u32[0]) r_5 = spu_fa(r_5, r_20);
        r_4 = spu_cfltu(r_4, 173);
        r_3 = spu_cfltu(r_5, 173);
        r_2 = spu_cfltu(r_7, 173);
        r_4 = spu_shli(r_4, 11);
        r_3 = spu_shli(r_3, 22);
        r_2 = spu_or(r_2, r_4);
        r_2 = spu_or(r_2, r_3);
        const uint32_t pk = __builtin_bswap32(r_2._u32[0]);
        memcpy(ls + dst, &pk, 4);
        i++; did = 1;
        n = rdw(ls, s + 8);
    }
    __atomic_add_fetch(&g_kiters, i - r24->_u32[0], __ATOMIC_RELAXED);
    if (!did) return;
    r24->_u32[0] = r24->_u32[1] = r24->_u32[2] = r24->_u32[3] = i;   /* ai on the il(0) splat counter */
    u128 at; at._u32[0] = at._u32[1] = at._u32[2] = at._u32[3] = 0; at._u32[0] = s + 8;
    *r6 = spu_rotqby(spu_ls_read128(ctx, s + 8), at);           /* as the loop tail reads it */
}

/* ---- the blend loop of 0x4D50 (on the PS5 ~85% of the face job in Shen's escape: flight 126
 * profile, log 145) ----
 * One iteration j: the u16 at r_19 + 2j is a vertex index; when it lies in the window
 * [r_28, r_28 + r_26) its three signed delta bytes (r_7 + 3j) become a float vector (r_31), and
 *  mode 1 (r_36): three s16 at r_18 + idx * r_27 are transformed by two 4x4 matrices (r_32,
 *                 r_33) with r_39 * r_31 added between, scaled and stored back as s16;
 *  mode 2 (r_38): the packed normal at r_18 + idx * r_27 is unpacked (the tables above), gets
 *                 r_39 * r_31 added, is normalised and packed back.
 * Same rules as the 0x5530 kernel: lifted statements one for one with the unpack as tables, and
 * the tree runs the LAST iteration that does any work (and the skips after it), so every
 * register ends as lifted. The window test is done ahead over the index list to find that
 * iteration; a store that would hit the index or delta lists stops the kernel. */
static inline uint32_t rdh(const uint8_t* ls, uint32_t a)    /* the halfword at a (wraps in its quadword) */
{
    const uint8_t* q = ls + (a & 0x3FFF0u);
    return ((uint32_t)q[a & 15u] << 8) | q[(a + 1) & 15u];
}
static inline uint32_t rdb(const uint8_t* ls, uint32_t a) { return ls[a & 0x3FFFFu]; }
static inline void wrh(uint8_t* ls, uint32_t a, uint32_t v) { a &= 0x3FFFEu; ls[a] = (uint8_t)(v >> 8); ls[a + 1] = (uint8_t)v; }
static inline int in_win(uint32_t idx, uint32_t r28, uint32_t r26) { const int32_t d = (int32_t)(idx - r28); return d >= 0 && (int32_t)r26 > d; }
static inline int hits(uint32_t a, uint32_t len, uint32_t lo, uint32_t hi)   /* [a, a+len) meets [lo, hi) */
{
    return a < hi && lo < a + len;
}
static unsigned long long g_bcalls, g_biters, g_bstop;

void hs_bs_k4d50(spu_context* ctx, uint8_t* ls, u128* r15, u128* r14, u128* r31, u128 r1,
                 u128 r18, u128 r19, u128 r24, u128 r26, u128 r27, u128 r28, u128 r32, u128 r33,
                 u128 r36, u128 r38, u128 r39, u128 r53)
{
    if (!__atomic_load_n(&hs_jobnt_bs_fast, __ATOMIC_RELAXED)) return;
    const unsigned long long kc = __atomic_add_fetch(&g_bcalls, 1, __ATOMIC_RELAXED);
    if (kc == 64 || (kc & 0x3FFFu) == 0)
        fprintf(stderr, "[bs-native] blend kernel: calls %llu, iterations %llu (%.0f a call), stopped early %llu\n", kc,
                g_biters, (double)g_biters / (double)kc, g_bstop);
    if ((r1._u32[0] & 15u) || !tables()) return;
    const uint32_t n = r24._u32[0], b19 = r19._u32[0], w26 = r26._u32[0], w28 = r28._u32[0];
    const uint32_t m1 = r36._u32[0] != 0, m2 = !m1 && r38._u32[0] != 0;
    uint32_t j = r15->_u32[0];
    if (j >= n) return;
    /* the last iteration that does work: the tree's */
    uint32_t last = n - 1;
    if (m1 || m2) {
        uint32_t k = n;
        while (k > j && !in_win(rdh(ls, b19 + 2 * (k - 1)), w28, w26)) k--;
        if (k > j) last = k - 1;
    }
    if (last <= j) return;
    const uint32_t d0 = r14->_u32[0];                        /* delta bytes of iteration j */
    const uint32_t il_lo = b19 & 0x3FFFFu, il_hi = il_lo + 2 * (n - j) + 2;
    const uint32_t dl_lo = d0 & 0x3FFFFu, dl_hi = dl_lo + 3 * (n - j) + 3;
    const u128 r_44 = splat(0), r_10z = splat(0), r_56 = splat(0x38000100u), r_55 = splat(0x46FFFE00u),
               r_46 = splat(0x3F000000u), r_47 = splat(0x3F800001u), r_54 = splat(0x3F800000u),
               r_57 = splat(0x44FFE000u), r_11 = splat(0x447FC000u), r_8c = splat(0x43FF8000u);
    u128 r_34; r_34._u32[0] = r_34._u32[1] = r_34._u32[2] = r_34._u32[3] = 0x00010203u;  /* ila 0x10203 */
    u128 v31 = *r31;
    const uint32_t start = j;
    uint32_t d = d0;
    for (; j < last; j++, d += 3) {
        if (ctx->int_enable && (ctx->event_status & ctx->event_mask)) break;   /* the tree's interrupt check */
        const uint32_t idx = rdh(ls, b19 + 2 * j);
        if (!in_win(idx, w28, w26)) continue;
        if (!m1 && !m2) continue;
        const uint32_t r5 = idx - w28;
        const uint32_t off = r18._u32[0] + r5 * r27._u32[0];
        if (m1 ? (hits(off & 0x3FFFFu, 6, il_lo, il_hi) || hits(off & 0x3FFFFu, 6, dl_lo, dl_hi))
               : (hits(off & 0x3FFFCu, 4, il_lo, il_hi) || hits(off & 0x3FFFCu, 4, dl_lo, dl_hi))) {
            __atomic_add_fetch(&g_bstop, 1, __ATOMIC_RELAXED);
            break;
        }
        /* the delta bytes: xsbh, xshw, csflt 155 of each, into words 0..2 of r_31 */
        u128 db; db._u32[0] = (uint32_t)(int32_t)(int8_t)rdb(ls, d); db._u32[1] = (uint32_t)(int32_t)(int8_t)rdb(ls, d + 1);
        db._u32[2] = (uint32_t)(int32_t)(int8_t)rdb(ls, d + 2); db._u32[3] = 0;
        db = spu_csflt(db, 155);
        v31._u32[0] = db._u32[0]; v31._u32[1] = db._u32[1]; v31._u32[2] = db._u32[2];
        if (m1) {
            const uint32_t a = off;
            const u128 r_6 = spu_ls_read128(ctx, r32._u32[0] + 0x0), r_9 = spu_ls_read128(ctx, r32._u32[0] + 0x10),
                       r_7 = spu_ls_read128(ctx, r32._u32[0] + 0x20), r_8 = spu_ls_read128(ctx, r32._u32[0] + 0x30),
                       r_10 = spu_ls_read128(ctx, r33._u32[0] + 0x0), r_11m = spu_ls_read128(ctx, r33._u32[0] + 0x10),
                       r_12 = spu_ls_read128(ctx, r33._u32[0] + 0x20), r_13 = spu_ls_read128(ctx, r33._u32[0] + 0x30);
            u128 h; h._u32[0] = (uint32_t)(int32_t)(int16_t)rdh(ls, a); h._u32[1] = (uint32_t)(int32_t)(int16_t)rdh(ls, a + 2);
            h._u32[2] = (uint32_t)(int32_t)(int16_t)rdh(ls, a + 4); h._u32[3] = 0;
            u128 r_2 = spu_csflt(h, 155), r_3, r_4, r_5;
            r_2._u32[3] = r_44._u32[3];
            r_2 = spu_fm(r_2, r_56);
            r_5 = r_2;
            r_3 = spu_rotqbyi(r_2, 4);
            r_4 = spu_rotqbyi(r_2, 8);
            r_5 = spu_shufb(r_5, r_5, r_34);
            r_2 = spu_rotqbyi(r_2, 12);
            r_3 = spu_shufb(r_3, r_3, r_34);
            r_4 = spu_shufb(r_4, r_4, r_34);
            r_5 = spu_fma(r_5, r_6, r_44);
            r_2 = spu_shufb(r_2, r_2, r_34);
            r_3 = spu_fma(r_3, r_9, r_5);
            r_4 = spu_fma(r_4, r_7, r_3);
            r_2 = spu_fma(r_2, r_8, r_4);
            r_2 = spu_fma(r39, v31, r_2);
            r_5 = r_2;
            r_3 = spu_rotqbyi(r_2, 4);
            r_4 = spu_rotqbyi(r_2, 8);
            r_5 = spu_shufb(r_5, r_5, r_34);
            r_2 = spu_rotqbyi(r_2, 12);
            r_3 = spu_shufb(r_3, r_3, r_34);
            r_4 = spu_shufb(r_4, r_4, r_34);
            r_5 = spu_fma(r_5, r_10, r_44);
            r_2 = spu_shufb(r_2, r_2, r_34);
            r_3 = spu_fma(r_3, r_11m, r_5);
            r_4 = spu_fma(r_4, r_12, r_3);
            r_2 = spu_fma(r_2, r_13, r_4);
            r_2 = spu_fm(r_2, r_55);
            r_2 = spu_cflts(r_2, 173);                          /* words 0..2 = the three cflts */
            wrh(ls, a, r_2._u32[0]);
            wrh(ls, a + 2, r_2._u32[1]);
            wrh(ls, a + 4, r_2._u32[2]);
        } else {
            u128 r_7 = r53, r_2, r_3, r_4, r_5, r_6, r_8;
            unpack(&r_7, rdw(ls, off));
            r_4 = spu_fma(r39, v31, r_7);
            r_7 = r_4;
            r_6 = spu_rotqbyi(r_4, 4);
            r_4 = spu_rotqbyi(r_4, 8);
            r_3 = spu_fm(r_6, r_6);
            r_3 = spu_fma(r_7, r_7, r_3);
            r_3 = spu_fma(r_4, r_4, r_3);
            r_2 = spu_frsqest(r_3);
            r_2 = spu_fi(r_3, r_2);
            r_3 = spu_fm(r_2, r_3);
            r_5 = spu_fm(r_3, r_46);
            r_2 = spu_fnms(r_2, r_3, r_47);
            r_2 = spu_fma(r_2, r_5, r_3);
            r_3 = spu_frest(r_2);
            r_3 = spu_fi(r_2, r_3);
            r_5 = spu_fm(r_54, r_3);
            r_2 = spu_fnms(r_5, r_2, r_54);
            r_2 = spu_fma(r_2, r_3, r_5);
            r_3 = spu_fm(r_2, r_11);
            r_2 = spu_fm(r_2, r_8c);
            r_7 = spu_fm(r_7, r_3);
            r_6 = spu_fm(r_6, r_3);
            r_8 = spu_fm(r_4, r_2);
            if (spu_fcgt(r_10z, r_7)._u32[0]) r_7 = spu_fa(r_7, r_57);
            if (spu_fcgt(r_10z, r_6)._u32[0]) r_6 = spu_fa(r_6, r_57);
            if (spu_fcgt(r_10z, r_8)._u32[0]) r_8 = spu_fa(r_8, r_11);
            r_4 = spu_cfltu(r_6, 173);
            r_3 = spu_cfltu(r_8, 173);
            r_2 = spu_cfltu(r_7, 173);
            r_4 = spu_shli(r_4, 11);
            r_3 = spu_shli(r_3, 22);
            r_2 = spu_or(r_2, r_4);
            r_2 = spu_or(r_2, r_3);
            const uint32_t pk = __builtin_bswap32(r_2._u32[0]);
            memcpy(ls + (off & 0x3FFFCu), &pk, 4);
        }
    }
    __atomic_add_fetch(&g_biters, j - start, __ATOMIC_RELAXED);
    if (j == start) return;
    *r31 = v31;
    r15->_u32[0] = r15->_u32[1] = r15->_u32[2] = r15->_u32[3] = j;        /* ai 1 on the fsmbi(0) splat */
    for (int k = 0; k < 4; k++) r14->_u32[k] += 3 * (j - start);           /* ai 3 on every word */
}

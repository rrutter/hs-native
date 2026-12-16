/* Hand-written kernel for the cloth ("flags") job's constraint loop, 0x4268 in function
 * 0x4138 of module 56273C8E (75-81% of a flags job).
 *
 * What one iteration does (i = the loop counter):
 *   C  = constraints + 8 * i          two 16-bit point indices A, B and a float rest length
 *   d  = P[B] - P[A]                  (four floats)
 *   len = sqrt(d.d)                   frsqest + fi + one Newton step
 *   err = len - rest * scale          (scale = the float at S + 24)
 *   maxerr = max(maxerr, |err|)
 *   P[A] += d/len * wA*err/(wA+wB)    both divides are frest + fi + one Newton step
 *   P[B] -= d/len * wB*err/(wA+wB)    (P[B] is read again after P[A] was stored)
 * A constraint reads what the one before it wrote, so the order is kept.
 *
 * Exactness: every float is made by the lifted code's own helpers (spu_helpers.h, same
 * compile flags), in the lifted code's order. What is gone is bookkeeping: the two indices
 * and the two weights are read as a halfword / a word instead of a quadword load and a
 * rotate, three shuffles that copy word 0 to all words are that copy, 1/(wA+wB) is made
 * once instead of twice (the same operations on the same input), and the counter is an
 * integer. The helpers work lane by lane, so word 0 of the weights' chain does not depend
 * on the other words (which the lifted code fills with neighbouring memory and never uses).
 * The other words of err DO reach a register (the running maximum, $22), so err keeps all
 * four words: the rest-length and scale quadwords are loaded and rotated as in the lift.
 * Registers: the kernel runs every iteration but the LAST; the native tree runs that one,
 * so every scratch register ends as in the lifted code. It hands back the counter ($20,
 * $21) and the maximum ($22). It stops (the tree goes on from where it is) when an
 * interrupt is pending or a point store would land on the quadword holding the count.
 * Checked by HS_FLAGS_NATIVE=2 with HS_FLAGS_NATIVE_KERNEL=1 (every register and all of
 * local store, byte for byte, against the lifted function). */
#include <stdlib.h>
#include "spu_context.h"
#include "spu_helpers.h"
#include <stdio.h>
#include <string.h>

extern int hs_jobnt_flags_fast;

static unsigned long long g_kcalls, g_kiters, g_kstop;   /* no lock: approximate */

static inline u128 splat(uint32_t v) { u128 r; r._u32[0] = r._u32[1] = r._u32[2] = r._u32[3] = v; return r; }
static inline u128 rdq(const uint8_t* ls, uint32_t a)
{
    u128 v; uint32_t w[4];
    memcpy(w, ls + (a & 0x3FFF0u), 16);
    for (int i = 0; i < 4; i++) v._u32[i] = __builtin_bswap32(w[i]);
    return v;
}
static inline void wrq(uint8_t* ls, uint32_t a, u128 v)
{
    uint32_t w[4];
    for (int i = 0; i < 4; i++) w[i] = __builtin_bswap32(v._u32[i]);
    memcpy(ls + (a & 0x3FFF0u), w, 16);
}
/* the low halfword of word 0 of rotqby(quadword holding a, a + 14): the two bytes at a,
 * the second one wrapping inside the quadword as the rotate does */
static inline uint32_t rdh(const uint8_t* ls, uint32_t a)
{
    const uint8_t* q = ls + (a & 0x3FFF0u);
    const uint32_t o = a & 15u;
    return ((uint32_t)q[o] << 8) | q[(o + 1) & 15u];
}
/* word 0 of rotqby(quadword holding a, a) */
static inline uint32_t rdw(const uint8_t* ls, uint32_t a)
{
    const uint8_t* q = ls + (a & 0x3FFF0u);
    const uint32_t o = a & 15u;
    if (o <= 12u) { uint32_t w; memcpy(&w, q + o, 4); return __builtin_bswap32(w); }
    return ((uint32_t)q[o] << 24) | ((uint32_t)q[(o + 1) & 15u] << 16) | ((uint32_t)q[(o + 2) & 15u] << 8) | q[(o + 3) & 15u];
}

/* Called by the tree once, where 0x4238's constants fall into the loop head 0x4268.
 * r14 = S (the cloth block), r15 = P (points, 16 bytes each), r16 = weights (4 bytes a
 * point), r17 = constraints (8 bytes each). */
void hs_flags_k4268(spu_context* ctx, uint8_t* ls, u128* r20, u128* r21, u128* r22, u128 r14, u128 r15, u128 r16, u128 r17)
{
    if (!__atomic_load_n(&hs_jobnt_flags_fast, __ATOMIC_RELAXED)) return;
    const uint32_t S = r14._u32[0], P = r15._u32[0], W = r16._u32[0], CN = r17._u32[0];
    const uint32_t cnt_q = (S + 0x100u) & 0x3FFF0u;                 /* the count: the first two bytes of this quadword */
    const u128 r_23 = splat(24), r_24 = splat(0x3F800001u), r_27 = splat(0), r_28 = splat(0x3F000000u),
               sign = splat(0x80000000u);
    {   /* HS_FLAGS_CENSUS=<calls>: one line per solver call (which thread, how many constraints, a hash of
         * the point-index pairs, a hash with the rest lengths) -- do flags in a row share a shape? */
        static int cen = -1; static long cen_n;
        if (cen < 0) { const char* e = getenv("HS_FLAGS_CENSUS"); cen = e ? atoi(e) : 0; }
        if (cen > 0 && __atomic_fetch_add(&cen_n, 1, __ATOMIC_RELAXED) < cen) {
            const uint32_t n = ((uint32_t)ls[cnt_q] << 8) | ls[cnt_q + 1];
            uint32_t h1 = 2166136261u, h2 = 2166136261u;
            for (uint32_t k = 0; k < n; k++) {
                const uint32_t c = (CN + (k << 3)) & 0x3FFFFu;
                for (int b = 0; b < 8; b++) { const uint8_t v = ls[(c + b) & 0x3FFFFu]; if (b < 4) h1 = (h1 ^ v) * 16777619u; h2 = (h2 ^ v) * 16777619u; }
            }
            fprintf(stderr, "[flags-census] ctx %p n %u pairs %08X all %08X S %05X P %05X W %05X C %05X i %u\n",
                    (void*)ctx, n, h1, h2, S, P, W, CN, r20->_u32[0]);
        }
    }
    uint32_t i = r20->_u32[0];
    u128 r_22 = *r22;
    uint32_t did = 0;
    int stopped = 0;
    for (;;) {
        const uint32_t count = ((uint32_t)ls[cnt_q] << 8) | ls[cnt_q + 1];
        if (!(count > i + 1)) break;                                /* the last one is the tree's */
        if (ctx->int_enable && (ctx->event_status & ctx->event_mask)) { stopped = 1; break; }
        const uint32_t C = CN + (i << 3);
        const uint32_t A = rdh(ls, C), B = rdh(ls, C + 2);
        const uint32_t aA = P + (A << 4), aB = P + (B << 4);
        if ((aA & 0x3FFF0u) == cnt_q || (aB & 0x3FFF0u) == cnt_q) { stopped = 1; break; }
        const u128 r_9 = spu_rotqby(rdq(ls, S + 24), r_23);        /* scale (all four words, as loaded) */
        u128 r_8 = spu_rotqby(rdq(ls, C + 4), splat(C + 4));       /* rest length (all four words) */
        const u128 r_12 = rdq(ls, aA);
        u128 r_7 = rdq(ls, aB);
        u128 r_6 = splat(rdw(ls, W + (B << 2)));                    /* wB */
        u128 r_5 = splat(rdw(ls, W + (A << 2)));                    /* wA */
        u128 r_2, r_3, r_4, r_30;
        /* from here the lifted statements in their order */
        r_7 = spu_fs(r_7, r_12);
        r_3 = spu_fm(r_7, r_7);
        r_4 = spu_rotqbyi(r_7, 4);
        const u128 r_11 = spu_fa(r_5, r_6);
        r_4 = spu_fma(r_4, r_4, r_3);
        u128 r_29 = spu_frest(r_11);
        r_29 = spu_fi(r_11, r_29);
        r_2 = spu_rotqbyi(r_4, 8);
        r_2 = spu_fa(r_2, r_4);
        r_3 = spu_frsqest(r_2);
        r_3 = spu_fi(r_2, r_3);
        r_2 = spu_fm(r_3, r_2);
        r_4 = spu_fm(r_2, r_28);
        r_3 = spu_fnms(r_3, r_2, r_24);
        r_3 = spu_fma(r_3, r_4, r_2);
        r_8 = spu_fnms(r_8, r_9, r_3);
        r_3 = splat(r_3._u32[0]);
        r_2 = spu_frest(r_3);
        r_5 = spu_fm(r_5, r_8);
        r_6 = spu_fm(r_6, r_8);
        r_2 = spu_fi(r_3, r_2);
        const u128 neg = spu_xor(r_8, sign);
        r_4 = spu_fcgt(r_27, r_8);
        r_30 = spu_fm(r_5, r_29);
        r_8 = spu_selb(r_8, neg, r_4);
        r_3 = spu_fnms(r_3, r_2, r_24);
        r_4 = spu_fcgt(r_8, r_22);
        r_5 = spu_fnms(r_30, r_11, r_5);
        r_22 = spu_selb(r_22, r_8, r_4);
        r_3 = spu_fma(r_3, r_2, r_2);
        r_5 = spu_fma(r_5, r_29, r_30);
        r_7 = spu_fm(r_7, r_3);
        r_5 = splat(r_5._u32[0]);
        r_5 = spu_fma(r_7, r_5, r_12);
        r_30 = spu_fm(r_6, r_29);
        wrq(ls, aA, r_5);
        r_6 = spu_fnms(r_30, r_11, r_6);
        r_2 = rdq(ls, aB);
        r_6 = spu_fma(r_6, r_29, r_30);
        r_6 = splat(r_6._u32[0]);
        r_7 = spu_fnms(r_7, r_6, r_2);
        wrq(ls, aB, r_7);
        i++; did++;
    }
    if (did) {
        *r22 = r_22;
        *r20 = splat(i);                                            /* and(r21, 0xFFFF): i < count <= 0xFFFF */
        for (int k = 0; k < 8; k++) r21->_u16[k] = (uint16_t)i;     /* ahi(r21, 1) from 0, once an iteration */
    }
    const unsigned long long kc = __atomic_add_fetch(&g_kcalls, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_kiters, did, __ATOMIC_RELAXED);
    if (stopped) __atomic_add_fetch(&g_kstop, 1, __ATOMIC_RELAXED);
    if (kc == 64 || (kc & 0xFFFFu) == 0)
        fprintf(stderr, "[flags-native] loop kernel: calls %llu, constraints %llu (%.0f a call), stopped early %llu\n", kc,
                g_kiters, (double)g_kiters / (double)kc, g_kstop);
}

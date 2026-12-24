/* Cloth ("flags") job, module 56273C8E: the solver function 0x4138 written by hand for
 * one to four flags side by side.
 *
 * Why (Russ, 2026-12-10: "cant we BATCH 173 flags?"): the game runs one job per flag, and
 * the solver's costly steps (the reciprocal and reciprocal-square-root estimates with their
 * table lookups) work on four lanes and use one. Four flags side by side fill the lanes.
 * Each flag gets the lifted code's operations on its own values in the lifted order, so the
 * result is the same bit for bit; only the lanes nobody reads are not computed.
 *
 * What 0x4138 does ($3 = S, the cloth block; $4 = P, the points, 16 bytes each):
 *   W  = word(S+252) + S+252   weights, 4 bytes a point
 *   CN = word(S+260) + S+260   constraints, 8 bytes each: point A (u16), point B (u16), rest length (float)
 *   if count (u16 at the start of S+0x100's quadword) != 0, do { one constraint } while (count > ++i):
 *       d = P[B] - P[A];  len = sqrt(d.d) by frsqest + fi + one Newton step
 *       err = len - rest * scale (scale = the word 8 bytes into S+24's quadword)
 *       max = max(max, |err|)
 *       P[A] += d/len * (wA*err / (wA+wB));  P[B] (read again) -= d/len * (wB*err / (wA+wB))
 *   then the pins: for each pair (u16 source, u16 destination) at word0(S+0x120's quadword) + S+288,
 *       P[destination] = SRC[source], SRC = word(S+280) + S+280; count = u16 at bytes 12,13 of S+284's quadword
 *   returns max in $3.
 * Every read is from the live local store at the point in the iteration where the lifted
 * code reads it (all inputs before the first store, P[B] again after P[A] is stored, the
 * count after both stores), so a store that lands on any input behaves as in the lift.
 *
 * What is NOT reproduced: lanes 1-3 of the error and of $3 (the lift computes them from the
 * bytes after the rest length; the caller at 0x5068 tests lane 0 only and overwrites $3 on
 * every path), and the scratch registers $2..$30 (the caller and 0x5094/0x50A0/0x5028 write
 * each of them before reading it). The function has no stack frame and no channel access.
 *
 *   HS_FLAGS_X4=1          every solver call through this function, one flag at a time
 *   HS_FLAGS_X4=2          BATCH: a worker holds up to four flag jobs (SDK wwsjob_native.c, the batch
 *                          runner); each parks at its solver call and this function does all of
 *                          them side by side. A lone flag goes through the native tree.
 *   HS_FLAGS_X4=3          batch with a check: every batched flag also runs through the native tree
 *                          on a copy, whole local store and returned error compared
 *   HS_FLAGS_X4_AB=<secs>  batching and not batching in turns ("[flags-x4] batch on|off"); in the off
 *                          turns a flag job runs as HS_FLAGS_NATIVE says (0 = the lifted code)
 *   HS_FLAGS_X4TEST=<n>    self-test, every n-th group of four calls on a thread: the four calls'
 *                          local stores and registers are copied, run through the native tree
 *                          (hs_jobnt_flags.c, proven against the lift) and through this
 *                          function (four at once, or one at a time on odd groups), and the
 *                          whole local store and lane 0 of $3 are compared. The game's own
 *                          call then goes on as usual. */
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "spu_context.h"
#include "spu_helpers.h"
#include <x86intrin.h>

#if defined(_MSC_VER) && !defined(__clang__)
#  define FX_TLS __declspec(thread)
#else
#  define FX_TLS __thread
#endif

int hs_jobnt_flags_hook(spu_context* ctx, void (*lifted)(spu_context*), int (*nat)(spu_context*), unsigned addr);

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
/* word 0 of rotqby(the quadword holding a, rot) */
static inline uint32_t rdw_rot(const uint8_t* ls, uint32_t a, uint32_t rot)
{
    const uint8_t* q = ls + (a & 0x3FFF0u);
    const uint32_t o = rot & 15u;
    if (o <= 12u) { uint32_t w; memcpy(&w, q + o, 4); return __builtin_bswap32(w); }
    return ((uint32_t)q[o] << 24) | ((uint32_t)q[(o + 1) & 15u] << 16) | ((uint32_t)q[(o + 2) & 15u] << 8) | q[(o + 3) & 15u];
}
static inline uint32_t rdw(const uint8_t* ls, uint32_t a) { return rdw_rot(ls, a, a); }
/* the two bytes at a, the second one wrapping inside a's quadword */
static inline uint32_t rdh(const uint8_t* ls, uint32_t a)
{
    const uint8_t* q = ls + (a & 0x3FFF0u);
    const uint32_t o = a & 15u;
    return ((uint32_t)q[o] << 8) | q[(o + 1) & 15u];
}
static inline uint32_t count_of(const uint8_t* ls, uint32_t S)
{
    const uint8_t* q = ls + ((S + 0x100u) & 0x3FFF0u);
    return ((uint32_t)q[0] << 8) | q[1];
}
static inline uint32_t pins_of(const uint8_t* ls, uint32_t S)
{
    const uint8_t* q = ls + ((S + 284u) & 0x3FFF0u);
    return ((uint32_t)q[12] << 8) | q[13];
}

typedef struct { uint8_t* ls; uint32_t S, P, W, CN, i, max; int act; } FX;

static unsigned long long g_x4_calls, g_x4_flags, g_x4_iters;   /* no lock: approximate */

#ifdef HS_CLOTH_NANLOG        /* diagnostic builds only: hs_cloth_nan.h */
static int cn_on(void);
static void cn_coincide(spu_context* ctx, uint32_t S, uint32_t P, uint32_t i, uint32_t a, uint32_t b, uint32_t wa, uint32_t wb);
#endif

/* The pins, after the constraints. */
static void fx_pins(uint8_t* ls, uint32_t S, uint32_t P)
{
    if (pins_of(ls, S) == 0) return;
    const uint32_t pins = rdw_rot(ls, S + 0x120u, 0) + S + 288u;
    const uint32_t SRC = rdw(ls, S + 280u) + S + 280u;
    uint32_t k = 0;
    do {
        const uint32_t a = pins + (k << 3);
        const uint32_t src = rdh(ls, a), dst = rdh(ls, a + 2);
        wrq(ls, (dst << 4) + P, rdq(ls, (src << 4) + SRC));
        k = (k + 1) & 0xFFFFu;
    } while (pins_of(ls, S) > k);
}

/* 0x4138 for cx[0..n-1], n = 1..4. Every context is at the function's entry with interrupts
 * off (the caller checks). Leaves lane 0 of $3 (all four lanes carry it); pc is the caller's. */
void hs_flags_4138_hand(spu_context** cx, int n)
{
    FX fx[4];
    int active = 0;
    for (int f = 0; f < n; f++) {
        FX* x = &fx[f];
        x->ls = cx[f]->ls;
        x->S = cx[f]->gpr[3]._u32[0];
        x->P = cx[f]->gpr[4]._u32[0];
        x->W = rdw(x->ls, x->S + 252u) + x->S + 252u;
        x->CN = rdw(x->ls, x->S + 260u) + x->S + 260u;
        x->i = 0; x->max = 0;
        x->act = count_of(x->ls, x->S) != 0;
        active += x->act;
    }
    const u128 one1 = splat(0x3F800001u), half = splat(0x3F000000u), zero = splat(0), sign = splat(0x80000000u);
    u128 MAX = zero;
    unsigned long long iters = 0;
#ifdef HS_CLOTH_NANLOG
    const int look = cn_on();                               /* HS_FLAGS_NANLOG */
#endif
    while (active) {
        u128 d[4], pa[4], L, REST, SCALE, WA, WB;
        uint32_t aA[4], aB[4];
        for (int f = 0; f < 4; f++) {
            if (f >= n || !fx[f].act) {             /* an empty lane: harmless numbers, never stored */
                L._u32[f] = WA._u32[f] = WB._u32[f] = 0x3F800000u; REST._u32[f] = SCALE._u32[f] = 0;
                continue;
            }
            const FX* x = &fx[f];
            const uint8_t* ls = x->ls;
            const uint32_t C = x->CN + (x->i << 3);
            const uint32_t A = rdh(ls, C), B = rdh(ls, C + 2);
            aA[f] = x->P + (A << 4); aB[f] = x->P + (B << 4);
            SCALE._u32[f] = rdw_rot(ls, x->S + 24u, 24u);
            REST._u32[f] = rdw(ls, C + 4);
            pa[f] = rdq(ls, aA[f]);
            u128 r_7 = rdq(ls, aB[f]);
            WB._u32[f] = rdw(ls, x->W + (B << 2));
            WA._u32[f] = rdw(ls, x->W + (A << 2));
            r_7 = spu_fs(r_7, pa[f]);
            u128 r_3 = spu_fm(r_7, r_7);
            u128 r_4 = spu_rotqbyi(r_7, 4);
            r_4 = spu_fma(r_4, r_4, r_3);
            u128 r_2 = spu_rotqbyi(r_4, 8);
            r_2 = spu_fa(r_2, r_4);
            d[f] = r_7;
            L._u32[f] = r_2._u32[0];
#ifdef HS_CLOTH_NANLOG
            if (__builtin_expect(look, 0) && (L._u32[f] & 0x7F800000u) == 0) cn_coincide(cx[f], x->S, x->P, x->i, aA[f], aB[f], WA._u32[f], WB._u32[f]);
#endif
        }
        /* lane f = flag f; the lifted statements in their order */
        const u128 r_11 = spu_fa(WA, WB);
        u128 r_29 = spu_frest(r_11);
        r_29 = spu_fi(r_11, r_29);
        u128 r_3 = spu_frsqest(L);
        r_3 = spu_fi(L, r_3);
        u128 r_2 = spu_fm(r_3, L);
        u128 r_4 = spu_fm(r_2, half);
        r_3 = spu_fnms(r_3, r_2, one1);
        r_3 = spu_fma(r_3, r_4, r_2);                        /* len */
        u128 r_8 = spu_fnms(REST, SCALE, r_3);               /* err */
        r_2 = spu_frest(r_3);
        u128 r_5 = spu_fm(WA, r_8);
        u128 r_6 = spu_fm(WB, r_8);
        r_2 = spu_fi(r_3, r_2);
        const u128 neg = spu_xor(r_8, sign);
        r_4 = spu_fcgt(zero, r_8);
        u128 r_30 = spu_fm(r_5, r_29);
        r_8 = spu_selb(r_8, neg, r_4);
        r_3 = spu_fnms(r_3, r_2, one1);
        r_4 = spu_fcgt(r_8, MAX);
        r_5 = spu_fnms(r_30, r_11, r_5);
        MAX = spu_selb(MAX, r_8, r_4);
        r_3 = spu_fma(r_3, r_2, r_2);                        /* 1/len */
        r_5 = spu_fma(r_5, r_29, r_30);                      /* A's share */
        r_30 = spu_fm(r_6, r_29);
        r_6 = spu_fnms(r_30, r_11, r_6);
        r_6 = spu_fma(r_6, r_29, r_30);                      /* B's share */
        for (int f = 0; f < n; f++) {
            FX* x = &fx[f];
            if (!x->act) continue;
            uint8_t* ls = x->ls;
            const u128 t = spu_fm(d[f], splat(r_3._u32[f]));
            wrq(ls, aA[f], spu_fma(t, splat(r_5._u32[f]), pa[f]));
            const u128 pb = rdq(ls, aB[f]);
            wrq(ls, aB[f], spu_fnms(t, splat(r_6._u32[f]), pb));
            x->i = (x->i + 1) & 0xFFFFu;
            iters++;
            if (!(count_of(ls, x->S) > x->i)) { x->max = MAX._u32[f]; x->act = 0; active--; }
        }
    }
    for (int f = 0; f < n; f++) {
        FX* x = &fx[f];
        uint8_t* ls = x->ls;
        fx_pins(ls, x->S, x->P);
        cx[f]->gpr[3] = splat(x->max);
    }
    __atomic_fetch_add(&g_x4_iters, iters, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_x4_flags, (unsigned long long)n, __ATOMIC_RELAXED);
    const unsigned long long c = __atomic_add_fetch(&g_x4_calls, 1, __ATOMIC_RELAXED);
    if (c == 64 || (c & 0xFFFFu) == 0)
        fprintf(stderr, "[flags-x4] hand solver: %llu calls, %llu flags (%.2f a call), %llu constraints\n",
                c, g_x4_flags, (double)g_x4_flags / (double)c, g_x4_iters);
}

/* ---- eight constraints of one flag at a time ---- */
#include "hs_flags_wave.h"
static void fx_solve(spu_context** cx, int n)
{
    if (!__atomic_load_n(&g_wv_on, __ATOMIC_RELAXED)) { hs_flags_4138_hand(cx, n); return; }
    if (n == 1) { if (!hs_flags_4138_wave(cx, 1, NULL)) hs_flags_4138_hand(cx, 1); return; }
    spu_context* w[4]; spu_context* h[4]; const WvShape* sh[4]; int nw = 0, nh = 0;
    for (int k = 0; k < n; k++) { sh[nw] = wv_wide(cx[k]); if (sh[nw]) w[nw++] = cx[k]; else h[nh++] = cx[k]; }
    if (nw && !hs_flags_4138_wave(w, nw, sh)) hs_flags_4138_hand(w, nw);
    if (nh == 1 && hs_flags_4138_wave(h, 1, NULL)) return;
    if (nh) hs_flags_4138_hand(h, nh);
}

/* ---- self-test ---- */
#define FX_LS 0x40000u
typedef struct {
    uint8_t* snap[4]; u128 (*g)[128];
    uint8_t* a_ls[4]; uint8_t* b_ls[4];
    spu_context* a[4]; spu_context* b[4];
    int have; unsigned long long groups;
} FxTest;
static FX_TLS FxTest* t_test;
static unsigned long long g_t_groups, g_t_flags, g_t_bad;
static unsigned long long g_t_cyc[3], g_t_n[3];   /* cycles: the tree, four at once, one at a time */

static void x4_test(spu_context* ctx, int (*nat)(spu_context*), int every)
{
    FxTest* t = t_test;
    if (!t) {
        t = (FxTest*)calloc(1, sizeof *t);
        if (!t) return;
        t->g = (u128 (*)[128])malloc(4 * sizeof *t->g);
        for (int k = 0; k < 4; k++) {
            t->snap[k] = (uint8_t*)malloc(FX_LS); t->a_ls[k] = (uint8_t*)malloc(FX_LS); t->b_ls[k] = (uint8_t*)malloc(FX_LS);
            t->a[k] = (spu_context*)malloc(sizeof(spu_context)); t->b[k] = (spu_context*)malloc(sizeof(spu_context));
        }
        t_test = t;
    }
    if (t->have == 0 && (t->groups++ % (unsigned)every)) { t->have = -3; return; }   /* skip this group of four */
    if (t->have < 0) { t->have++; return; }
    memcpy(t->snap[t->have], ctx->ls, FX_LS);
    memcpy(t->g[t->have], ctx->gpr, sizeof t->g[0]);
    if (++t->have < 4) return;
    t->have = 0;
    for (int k = 0; k < 4; k++) {
        memcpy(t->a[k], ctx, sizeof(spu_context)); memcpy(t->b[k], ctx, sizeof(spu_context));
        t->a[k]->ls = t->a_ls[k]; t->b[k]->ls = t->b_ls[k];
        memcpy(t->a_ls[k], t->snap[k], FX_LS); memcpy(t->b_ls[k], t->snap[k], FX_LS);
        memcpy(t->a[k]->gpr, t->g[k], sizeof t->g[0]); memcpy(t->b[k]->gpr, t->g[k], sizeof t->g[0]);
    }
    int rc_bad = 0;
    const unsigned long long c0 = __rdtsc();
    for (int k = 0; k < 4; k++) if (nat(t->a[k]) != 0) rc_bad++;
    const unsigned long long c1 = __rdtsc();
    const unsigned long long grp = __atomic_add_fetch(&g_t_groups, 1, __ATOMIC_RELAXED);
    const int together = (grp & 1) == 0;
    if (together) fx_solve(t->b, 4);
    else for (int k = 0; k < 4; k++) fx_solve(&t->b[k], 1);
    const unsigned long long c2 = __rdtsc();
    __atomic_fetch_add(&g_t_cyc[0], c1 - c0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_t_cyc[together ? 1 : 2], c2 - c1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_t_n[together ? 1 : 2], 4, __ATOMIC_RELAXED);
    for (int k = 0; k < 4; k++) {
        __atomic_fetch_add(&g_t_flags, 1, __ATOMIC_RELAXED);
        const int bad_ls = memcmp(t->a_ls[k], t->b_ls[k], FX_LS) != 0;
        const int bad_r = t->a[k]->gpr[3]._u32[0] != t->b[k]->gpr[3]._u32[0];
        if (!bad_ls && !bad_r && !rc_bad) continue;
        const unsigned long long nb = __atomic_add_fetch(&g_t_bad, 1, __ATOMIC_RELAXED);
        if (nb <= 12) {
            uint32_t first = 0, cnt = 0;
            for (uint32_t i = 0; i < FX_LS; i++) if (t->a_ls[k][i] != t->b_ls[k][i]) { if (!cnt) first = i; cnt++; }
            const uint32_t S = t->g[k][3]._u32[0], P = t->g[k][4]._u32[0];
            fprintf(stderr, "[flags-x4] MISMATCH #%llu (%s, flag %d of the group): tree left early %d; max error tree %08X hand %08X; "
                            "%u bytes differ, first at 0x%05X (S 0x%05X P 0x%05X count %u pins %u)\n",
                    nb, together ? "four at once" : "one at a time", k, rc_bad, t->a[k]->gpr[3]._u32[0], t->b[k]->gpr[3]._u32[0],
                    cnt, first, S, P, count_of(t->snap[k], S), pins_of(t->snap[k], S));
        }
    }
    if (grp == 8 || (grp & 0x3FFu) == 0)
        fprintf(stderr, "[flags-x4] self-test: %llu groups, %llu flags compared (whole local store + returned error), MISMATCHES %llu; "
                        "kcycles a flag: tree %.1f, four at once %.1f, one at a time %.1f\n",
                grp, g_t_flags, g_t_bad, g_t_flags ? g_t_cyc[0] / 1000.0 / g_t_flags : 0.0,
                g_t_n[1] ? g_t_cyc[1] / 1000.0 / g_t_n[1] : 0.0, g_t_n[2] ? g_t_cyc[2] / 1000.0 / g_t_n[2] : 0.0);
}

static unsigned long long g_b_flags, g_b_bad, g_b_lone;
static void x4_at_exit(void)
{
    if (g_t_groups)
        fprintf(stderr, "[flags-x4] self-test at exit: %llu groups, %llu flags compared, MISMATCHES %llu\n", g_t_groups, g_t_flags, g_t_bad);
    if (g_b_flags)
        fprintf(stderr, "[flags-x4] batch check at exit: %llu flags compared, MISMATCHES %llu\n", g_b_flags, g_b_bad);
    if (g_wv_flags || g_wv_back)
        fprintf(stderr, "[flags-wave] at exit: %llu flags solved, %llu calls handed to the hand solver, %d shapes\n", g_wv_flags, g_wv_back, g_wv_ns);
    if (g_x4_calls)
        fprintf(stderr, "[flags-x4] hand solver at exit: %llu calls, %llu flags, %llu constraints\n", g_x4_calls, g_x4_flags, g_x4_iters);
}

/* ---- batch (SDK wwsjob_native.c: wwsjob_set_batch / wwsjob_native_park) ---- */
extern void wwsjob_set_batch(uint32_t module_sig, void (*fn)(spu_context**, int));
extern int wwsjob_native_can_park(spu_context*);
extern int wwsjob_native_park(spu_context*);
static int (*g_nat)(spu_context*);
static int g_batch_check;

/* Called by the worker with the contexts of its parked flag jobs, each at 0x4138's entry. */
static void flags_batch(spu_context** cx, int n)
{
    if (g_batch_check) {
        FxTest* t = t_test;
        if (!t) {
            t = (FxTest*)calloc(1, sizeof *t);
            for (int k = 0; k < 4; k++) { t->a_ls[k] = (uint8_t*)malloc(FX_LS); t->a[k] = (spu_context*)malloc(sizeof(spu_context)); }
            t_test = t;
        }
        if (!t->a_ls[0]) for (int k = 0; k < 4; k++) { t->a_ls[k] = (uint8_t*)malloc(FX_LS); t->a[k] = (spu_context*)malloc(sizeof(spu_context)); }
        int rc_bad = 0;
        for (int k = 0; k < n; k++) {
            memcpy(t->a[k], cx[k], sizeof(spu_context));
            t->a[k]->ls = t->a_ls[k];
            memcpy(t->a_ls[k], cx[k]->ls, FX_LS);
            if (g_nat(t->a[k]) != 0) rc_bad++;
        }
        fx_solve(cx, n);
        for (int k = 0; k < n; k++) {
            const unsigned long long c = __atomic_add_fetch(&g_b_flags, 1, __ATOMIC_RELAXED);
            const int bad = memcmp(t->a_ls[k], cx[k]->ls, FX_LS) != 0 || t->a[k]->gpr[3]._u32[0] != cx[k]->gpr[3]._u32[0] || rc_bad;
            if (bad) {
                const unsigned long long nb = __atomic_add_fetch(&g_b_bad, 1, __ATOMIC_RELAXED);
                if (nb <= 12) {
                    uint32_t first = 0, cnt = 0;
                    for (uint32_t i = 0; i < FX_LS; i++) if (t->a_ls[k][i] != cx[k]->ls[i]) { if (!cnt) first = i; cnt++; }
                    fprintf(stderr, "[flags-x4] BATCH MISMATCH #%llu (flag %d of %d): tree left early %d; max error tree %08X hand %08X; %u bytes differ, first at 0x%05X\n",
                            nb, k, n, rc_bad, t->a[k]->gpr[3]._u32[0], cx[k]->gpr[3]._u32[0], cnt, first);
                }
            }
            if (c == 64 || (c & 0x3FFFu) == 0)
                fprintf(stderr, "[flags-x4] batch check: %llu flags compared (whole local store + returned error), MISMATCHES %llu\n", c, g_b_bad);
        }
        return;
    }
    if (__atomic_load_n(&g_wv_on, __ATOMIC_RELAXED)) { fx_solve(cx, n); return; }
    if (n == 1) {                                   /* a lone flag: the tree with the hand loop is quicker */
        __atomic_fetch_add(&g_b_lone, 1, __ATOMIC_RELAXED);
        if (g_nat(cx[0]) != 0) {
            fprintf(stderr, "[flags-x4] FATAL: the native tree left 0x4138 early (pc 0x%05X)\n", cx[0]->pc & 0x3FFFCu);
            abort();
        }
        return;
    }
    hs_flags_4138_hand(cx, n);
}

/* HS_FLAGS_X4_AB: which turn it is. The clock is read on every 64th call of a thread only
 * (a clock read is a system call on the PS5). */
static int g_ab_secs, g_ab_off;
static void ab_tick(void)
{
    static FX_TLS unsigned t_n;
    if ((t_n++ & 63u) != 0) return;
    struct timespec ts;
#ifdef _WIN32
    timespec_get(&ts, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    if (g_wv_secs) {                                /* HS_FLAGS_WAVE_AB */
        const int on = !((ts.tv_sec / g_wv_secs) & 1);
        if (__atomic_exchange_n(&g_wv_on, on, __ATOMIC_RELAXED) != on) fprintf(stderr, "[flags-wave] %s\n", on ? "on" : "off");
    }
    if (!g_ab_secs) return;
    const int off = (int)((ts.tv_sec / g_ab_secs) & 1);
    if (__atomic_exchange_n(&g_ab_off, off, __ATOMIC_RELAXED) != off) fprintf(stderr, "[flags-x4] batch %s\n", off ? "off" : "on");
}

#ifdef HS_CLOTH_NANLOG
#include "hs_cloth_nan.h"
static int flags_hook_in(spu_context*, void (*)(spu_context*), int (*)(spu_context*), unsigned);
int hs_flags_hook(spu_context* ctx, void (*lifted)(spu_context*), int (*nat)(spu_context*), unsigned addr)
{
    if (__builtin_expect(addr == 0x4138u && cn_on(), 0)) {         /* HS_FLAGS_NANLOG=1: hs_cloth_nan.h */
        const uint32_t S = ctx->gpr[3]._u32[0], P = ctx->gpr[4]._u32[0];
        const unsigned long long lone = g_x4_flags;
        CnCtx* c = cn_begin(ctx);
        const int r = flags_hook_in(ctx, lifted, nat, addr);
        if (c && r) cn_end(c, ctx, S, P, g_x4_flags != lone ? "hand, or beside it" : "tree or lifted");   /* r = 0: the lifted code runs after this; the job's next call sees its result */
        return r;
    }
    return flags_hook_in(ctx, lifted, nat, addr);
}
#define HS_FLAGS_HOOK static int flags_hook_in
#else
#define HS_FLAGS_HOOK int hs_flags_hook
#endif
HS_FLAGS_HOOK(spu_context* ctx, void (*lifted)(spu_context*), int (*nat)(spu_context*), unsigned addr)
{
    static int s_mode = -1, s_test;
    if (__builtin_expect(s_mode < 0, 0)) {
        const char* e = getenv("HS_FLAGS_X4TEST");
        s_test = e ? atoi(e) : 0;
        e = getenv("HS_FLAGS_X4");
        const int m = e ? atoi(e) : 0;
        if (m || s_test) {
            atexit(x4_at_exit);
            fprintf(stderr, "[flags-x4] cloth solver 0x4138 by hand: HS_FLAGS_X4=%d, self-test every %d group(s) of four\n", m, s_test);
        }
        g_nat = nat;
        e = getenv("HS_FLAGS_WAVE"); g_wv_on = e && atoi(e) > 0;
        e = getenv("HS_FLAGS_WAVE_AB"); g_wv_secs = g_wv_on && e && atoi(e) > 0 ? atoi(e) : 0;
        if (g_wv_on) fprintf(stderr, "[flags-wave] cloth solver, eight constraints of a flag at a time: on%s\n", g_wv_secs ? ", in turns" : "");
        e = getenv("HS_FLAGS_X4_AB");
        g_ab_secs = e ? atoi(e) : 0;
        if (g_ab_secs < 0) g_ab_secs = 0;
        if (m >= 2) { g_batch_check = m == 3; wwsjob_set_batch(0x43E2EA02u /* the module's first word */, flags_batch); }
        s_mode = m;
    }
    {   /* the insertion-mask switch (hs_spu_ctl.c): its turns ride on this hook too (a level with cloth alone) */
        extern void hs_spu_ctl_tick(void);
        static FX_TLS unsigned t_ct;
        if (__builtin_expect(!(t_ct++ & 63u), 0)) hs_spu_ctl_tick();
    }
    if (addr == 0x4138u && (s_mode || s_test)) {
        /* only as the lift's own call (the caller drains to this return address), and with no interrupt
         * possible: the job runs with interrupts enabled but an empty event mask, and only the SPU's own
         * channel writes change the mask (the function has none), so the lift's check at the loop head
         * (enabled && status & mask) cannot fire inside it */
        const uint32_t ret = ctx->gpr[0]._u32[0] & 0x3FFFCu;
        { static unsigned long long s_seen; const unsigned long long k = __atomic_add_fetch(&s_seen, 1, __ATOMIC_RELAXED);
          if (k <= 4) fprintf(stderr, "[flags-x4] call %llu: depth %u, drain return 0x%05X, link 0x%05X, interrupts %u (event mask %08X), test %d mode %d\n",
                              k, (unsigned)ctx->host_depth, (unsigned)(ctx->drain_ret_pc & 0x3FFFCu), ret, (unsigned)ctx->int_enable, (unsigned)ctx->event_mask, s_test, s_mode); }
        if (ctx->host_depth && (ctx->drain_ret_pc & 0x3FFFCu) == ret && !(ctx->int_enable && ctx->event_mask)) {
            if (s_test > 0) x4_test(ctx, nat, s_test);
            if (s_mode == 1) {
                fx_solve(&ctx, 1);
                ctx->pc = ret;
                return 1;
            }
            if (g_ab_secs || g_wv_secs) ab_tick();
            if (s_mode >= 2 && !(g_ab_secs && __atomic_load_n(&g_ab_off, __ATOMIC_RELAXED)) && wwsjob_native_can_park(ctx) && wwsjob_native_park(ctx)) {
                ctx->pc = ret;                      /* flags_batch has done the function: lane 0 of $3 is its result */
                return 1;
            }
        }
    }
    return hs_jobnt_flags_hook(ctx, lifted, nat, addr);
}

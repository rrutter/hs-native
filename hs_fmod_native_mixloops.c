/* FMOD mixer SPU program (spu_33884ea3...): two small mix loops run as plain C loops.
 * Flight 63's PS5 profile of the mixer in a 1-1 fight: 0x1FA0 is 4.2% and 0x1E40 2.8%,
 * and each iteration is two or three trips through the lifted block dispatch.
 *
 *   mono -> 8 lanes (0x1FA0 body, test 0x1FF4 + 0x2000): two input samples per trip;
 *     each sample (word at r10, word at r10+4) is splatted and accumulated into two
 *     output quads with the gain quads r15 / r14; r10 += 8, r9 += 64.
 *     test: r2 = ceq(r17, r24); r7 = r10 + r8; r17 += 1; loop while r2 == 0.
 *   quad mix (0x1E40 body, test 0x1E8C): out[0..3] += in[0..3] * r15/r14/r15/r14;
 *     r10 += 64, r9 += 64.  test: r2 = ceq(r12, r23); r12 += 1; loop while r2 == 0.
 *
 * Hooked at each loop's test, entered before every trip. With n trips left, n-1 run
 * here: the lifted blocks transcribed op for op, with the same helpers, on local
 * copies of the registers, then written back, so the lifted code runs the last trip
 * and the exit and every register ends as it would have.
 * HS_FMOD_NATIVE=1 native, =2 verify (each trip predicted, checked at the next test:
 * registers and the four stored quads). HS_FMOD_MIX=0: these two hooks off (A/B). */
#define SPU_FLOAT_RZ_IMAGE 1
#include "spu_context.h"
#include "spu_helpers.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define HS_TLS __declspec(thread)
#else
#  define HS_TLS __thread
#endif

static int mix_mode(void)
{
    static int m = -1;
    if (m < 0) {
        const char* e = getenv("HS_FMOD_NATIVE");
        const char* d = getenv("HS_FMOD_MIX");
        m = (d && *d == '0') ? 0 : (e ? atoi(e) : 0);
    }
    return m;
}

static unsigned long long g_iters[2], g_checked[2], g_bad[2];
static void mix_report(int w)
{
    static HS_TLS unsigned long long last[2];
    const unsigned long long n = __atomic_load_n(&g_checked[w], __ATOMIC_RELAXED) +
                                 __atomic_load_n(&g_iters[w], __ATOMIC_RELAXED);
    if (n - last[w] < 1000000) return;
    last[w] = n;
    fprintf(stderr, "[fmod-native] %s loop: %llu native trips, %llu verified, %llu mismatched\n",
            w ? "quad-mix" : "mono-8", g_iters[w], g_checked[w], g_bad[w]);
}

/* verify state: the expected registers and stores after one trip */
typedef struct { int pending; int nr; int reg[10]; u128 val[10]; uint32_t addr[4]; u128 st[4]; } pred_t;
static HS_TLS pred_t t_pred[2];

static void pred_check(spu_context* ctx, int w)
{
    pred_t* p = &t_pred[w];
    if (!p->pending) return;
    p->pending = 0;
    __atomic_add_fetch(&g_checked[w], 1, __ATOMIC_RELAXED);
    int bad = -1;
    for (int i = 0; i < p->nr && bad < 0; i++)
        if (memcmp(&p->val[i], &ctx->gpr[p->reg[i]], sizeof(u128))) bad = p->reg[i];
    for (int i = 0; i < 4 && bad < 0; i++) {
        const u128 v = spu_ls_read128(ctx, p->addr[i]);
        if (memcmp(&v, &p->st[i], sizeof v)) bad = 1000 + i;
    }
    if (bad >= 0) {
        const unsigned long long n = __atomic_add_fetch(&g_bad[w], 1, __ATOMIC_RELAXED);
        if (n <= 8) fprintf(stderr, "[fmod-native] %s MISMATCH #%llu at %s %d\n", w ? "quad-mix" : "mono-8", n,
                            bad >= 1000 ? "store" : "r", bad >= 1000 ? bad - 1000 : bad);
    }
    mix_report(w);
}

/* ---- mono -> 8 lanes, hook at 0x1FF4 ---- */
int hs_native_fmod_mono8(spu_context* ctx, void (*lifted)(spu_context*))
{
    (void)lifted;
    const int m = mix_mode();
    if (!m) return 0;
    if (m == 2) pred_check(ctx, 0);
    const uint32_t n = ctx->gpr[24]._u32[0] - ctx->gpr[17]._u32[0];   /* trips left */
    if (n < 1 || n > (1u << 16)) return 0;
    u128 r2, r3, r4, r5, r6, r7 = ctx->gpr[7];
    u128 r9 = ctx->gpr[9], r10 = ctx->gpr[10], r17 = ctx->gpr[17];
    const u128 r8 = ctx->gpr[8], r14 = ctx->gpr[14], r15 = ctx->gpr[15], r19 = ctx->gpr[19], r24 = ctx->gpr[24];
    const uint32_t k = (m == 2) ? 1 : n - 1;
    if (!k) return 0;
    uint32_t sa[4] = {0};
    u128 sv[4];
    for (uint32_t i = 0; i < k; i++) {
        /* 0x1FF4 / 0x2000 */
        r2 = spu_ceq(r17, r24);
        r7 = spu_a(r10, r8);
        r17 = spu_ai(r17, 1);
        /* 0x1FA0 */
        r2 = spu_ls_read128(ctx, r10._u32[0] + 0x0);
        r5 = spu_ls_read128(ctx, r9._u32[0] + 0x0);
        r3 = spu_ls_read128(ctx, r9._u32[0] + 0x10);
        r6 = spu_ls_read128(ctx, r9._u32[0] + 0x20);
        r4 = spu_ls_read128(ctx, r9._u32[0] + 0x30);
        r2 = spu_rotqby(r2, r10);
        r2 = spu_shufb(r2, r2, r19);
        r3 = spu_fma(r2, r14, r3);
        r2 = spu_fma(r2, r15, r5);
        sa[1] = r9._u32[0] + 0x10; sv[1] = r3;
        sa[0] = r9._u32[0] + 0x0;  sv[0] = r2;
        if (m == 1) { spu_ls_write128(ctx, sa[1], r3); spu_ls_write128(ctx, sa[0], r2); }
        r2 = spu_ls_read128(ctx, r10._u32[0] + r8._u32[0]);
        r10 = spu_ai(r10, 8);
        r2 = spu_rotqby(r2, r7);
        r2 = spu_shufb(r2, r2, r19);
        r4 = spu_fma(r2, r14, r4);
        r2 = spu_fma(r2, r15, r6);
        sa[3] = r9._u32[0] + 0x30; sv[3] = r4;
        sa[2] = r9._u32[0] + 0x20; sv[2] = r2;
        if (m == 1) { spu_ls_write128(ctx, sa[3], r4); spu_ls_write128(ctx, sa[2], r2); }
        r9 = spu_ai(r9, 64);
    }
    if (m == 2) {
        /* the lifted trip has not written yet: in verify the loads above saw the same
         * memory it will (the stores of one trip do not feed its own loads unless the
         * in/out ranges overlap, which the check would then flag) */
        pred_t* p = &t_pred[0];
        const int regs[] = {2, 3, 4, 5, 6, 7, 9, 10, 17};
        const u128 vals[] = {r2, r3, r4, r5, r6, r7, r9, r10, r17};
        p->nr = 9;
        for (int i = 0; i < 9; i++) { p->reg[i] = regs[i]; p->val[i] = vals[i]; }
        for (int i = 0; i < 4; i++) { p->addr[i] = sa[i]; p->st[i] = sv[i]; }
        p->pending = 1;
        return 0;
    }
    ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6; ctx->gpr[7] = r7;
    ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[17] = r17;
    __atomic_add_fetch(&g_iters[0], k, __ATOMIC_RELAXED);
    mix_report(0);
    return 0;
}

/* ---- quad mix, hook at 0x1E8C ---- */
int hs_native_fmod_quadmix(spu_context* ctx, void (*lifted)(spu_context*))
{
    (void)lifted;
    const int m = mix_mode();
    if (!m) return 0;
    if (m == 2) pred_check(ctx, 1);
    const uint32_t n = ctx->gpr[23]._u32[0] - ctx->gpr[12]._u32[0];
    if (n < 1 || n > (1u << 16)) return 0;
    u128 r2, r3, r4, r5, r6;
    u128 r9 = ctx->gpr[9], r10 = ctx->gpr[10], r12 = ctx->gpr[12];
    const u128 r14 = ctx->gpr[14], r15 = ctx->gpr[15], r23 = ctx->gpr[23];
    const uint32_t k = (m == 2) ? 1 : n - 1;
    if (!k) return 0;
    uint32_t sa[4] = {0};
    u128 sv[4];
    for (uint32_t i = 0; i < k; i++) {
        /* 0x1E8C */
        r2 = spu_ceq(r12, r23);
        r12 = spu_ai(r12, 1);
        /* 0x1E40 */
        r2 = spu_ls_read128(ctx, r10._u32[0] + 0x0);
        r3 = spu_ls_read128(ctx, r9._u32[0] + 0x0);
        r4 = spu_ls_read128(ctx, r9._u32[0] + 0x10);
        r5 = spu_ls_read128(ctx, r9._u32[0] + 0x20);
        r6 = spu_ls_read128(ctx, r9._u32[0] + 0x30);
        r2 = spu_fma(r2, r15, r3);
        sa[0] = r9._u32[0] + 0x0; sv[0] = r2;
        if (m == 1) spu_ls_write128(ctx, sa[0], r2);
        r2 = spu_ls_read128(ctx, r10._u32[0] + 0x10);
        r2 = spu_fma(r2, r14, r4);
        sa[1] = r9._u32[0] + 0x10; sv[1] = r2;
        if (m == 1) spu_ls_write128(ctx, sa[1], r2);
        r2 = spu_ls_read128(ctx, r10._u32[0] + 0x20);
        r2 = spu_fma(r2, r15, r5);
        sa[2] = r9._u32[0] + 0x20; sv[2] = r2;
        if (m == 1) spu_ls_write128(ctx, sa[2], r2);
        r2 = spu_ls_read128(ctx, r10._u32[0] + 0x30);
        r10 = spu_ai(r10, 64);
        r2 = spu_fma(r2, r14, r6);
        sa[3] = r9._u32[0] + 0x30; sv[3] = r2;
        if (m == 1) spu_ls_write128(ctx, sa[3], r2);
        r9 = spu_ai(r9, 64);
    }
    if (m == 2) {
        pred_t* p = &t_pred[1];
        const int regs[] = {2, 3, 4, 5, 6, 9, 10, 12};
        const u128 vals[] = {r2, r3, r4, r5, r6, r9, r10, r12};
        p->nr = 8;
        for (int i = 0; i < 8; i++) { p->reg[i] = regs[i]; p->val[i] = vals[i]; }
        for (int i = 0; i < 4; i++) { p->addr[i] = sa[i]; p->st[i] = sv[i]; }
        p->pending = 1;
        return 0;
    }
    ctx->gpr[2] = r2; ctx->gpr[3] = r3; ctx->gpr[4] = r4; ctx->gpr[5] = r5; ctx->gpr[6] = r6;
    ctx->gpr[9] = r9; ctx->gpr[10] = r10; ctx->gpr[12] = r12;
    __atomic_add_fetch(&g_iters[1], k, __ATOMIC_RELAXED);
    mix_report(1);
    return 0;
}

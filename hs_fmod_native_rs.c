/* FMOD mixer SPU program (spu_33884ea3...), the resampler's hottest loop natively:
 * function 0x3070's 4-frames-per-iteration loop (0x3470-0x37F4, test at 0x37F8) reads
 * interleaved stereo 16-bit samples at a 32.32 fixed-point position and writes linearly
 * interpolated stereo floats:
 *     idx = pos >> 32, frac = float(pos & 0xFFFFFFFF) * 2^-32
 *     out = fma(s[idx], 1 - frac, s[idx+1] * frac)       s = int16 * 2^-15, per channel
 *     pos += step                                         (64-bit, stored back each frame)
 * pos is a big-endian doubleword at LS[r12], step at LS[r22], samples at r15 + 4*idx,
 * output at r14 (+32 per iteration), iteration counter r44 against r53.
 * The float ops are the very same SPU helpers the lifted code uses (lane by lane exact, or
 * the round-toward-zero path when the thread runs in that mode), four frames per op.
 * Like the mix loop: all but the last iteration here, the lifted code runs the last one, so
 * every register ends as before. HS_FMOD_NATIVE=1 native, =2 verify. */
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

static int rs_mode(void)
{
    static int m = -1;
    if (m < 0) { const char* e = getenv("HS_FMOD_NATIVE"); m = e ? atoi(e) : 0; }
    return m;
}

static inline uint32_t ls_w(const spu_context* c, uint32_t a)
{
    a &= SPU_LS_SIZE - 1;
    const uint8_t* p = &c->ls[a];
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static inline int32_t ls_h(const spu_context* c, uint32_t a)
{
    a &= SPU_LS_SIZE - 1;
    return (int16_t)(((uint16_t)c->ls[a] << 8) | c->ls[(a + 1) & (SPU_LS_SIZE - 1)]);
}
static inline void put_w(uint8_t* p, uint32_t w)
{
    p[0] = (uint8_t)(w >> 24); p[1] = (uint8_t)(w >> 16); p[2] = (uint8_t)(w >> 8); p[3] = (uint8_t)w;
}
static inline u128 splat(uint32_t w) { u128 r; r._u32[0] = r._u32[1] = r._u32[2] = r._u32[3] = w; return r; }

/* one iteration: out32 = the 32 output bytes, *pos advanced by 4 steps; posbytes = the 8
 * bytes left at LS[r12] */
static void rs_iter(const spu_context* ctx, uint32_t in, uint64_t* pos, uint64_t step, uint8_t* out32)
{
    u128 l0, l1, r0, r1, fr;
    uint64_t p = *pos;
    for (int f = 0; f < 4; f++) {
        const uint32_t a = in + 4u * (uint32_t)(p >> 32);
        l0._s32[f] = ls_h(ctx, a);
        r0._s32[f] = ls_h(ctx, a + 2);
        l1._s32[f] = ls_h(ctx, a + 4);
        r1._s32[f] = ls_h(ctx, a + 6);
        fr._u32[f] = (uint32_t)p;
        p += step;
    }
    *pos = p;
    const u128 k15 = splat(0x38000000u), k32 = splat(0x2F800000u), one = splat(0x3F800000u);
    const u128 frac = spu_fm(spu_cuflt(fr, 155), k32);
    const u128 w = spu_fs(one, frac);
    const u128 L0 = spu_fm(spu_csflt(l0, 155), k15), L1 = spu_fm(spu_csflt(l1, 155), k15);
    const u128 R0 = spu_fm(spu_csflt(r0, 155), k15), R1 = spu_fm(spu_csflt(r1, 155), k15);
    const u128 oL = spu_fma(L0, w, spu_fm(L1, frac));
    const u128 oR = spu_fma(R0, w, spu_fm(R1, frac));
    for (int f = 0; f < 4; f++) {
        put_w(out32 + 8 * f, oL._u32[f]);
        put_w(out32 + 8 * f + 4, oR._u32[f]);
    }
}

static HS_TLS int t_pending;
static HS_TLS uint32_t t_out, t_posa;
static HS_TLS uint8_t t_expect[32];
static HS_TLS uint64_t t_pos;
static unsigned long long g_rs_iters, g_rs_checked, g_rs_bad;

static void rs_report(void)
{
    static HS_TLS unsigned long long last;
    const unsigned long long n = __atomic_load_n(&g_rs_checked, __ATOMIC_RELAXED) +
                                 __atomic_load_n(&g_rs_iters, __ATOMIC_RELAXED);
    if (n - last < 200000) return;
    last = n;
    fprintf(stderr, "[fmod-native] resample loop: %llu native iterations, %llu verified, %llu mismatched\n",
            (unsigned long long)g_rs_iters, (unsigned long long)g_rs_checked, (unsigned long long)g_rs_bad);
}

static int ranges_overlap(uint32_t a, uint32_t an, uint32_t b, uint32_t bn)
{
    return a < b + bn && b < a + an;
}

/* hook at 0x37F8, the loop test (entered before the first iteration and after each one) */
int hs_native_fmod_resample(spu_context* ctx, void (*lifted)(spu_context*))
{
    (void)lifted;
    const int m = rs_mode();
    if (!m) return 0;
    if (m == 2 && t_pending) {   /* check the iteration the lifted code just ran */
        t_pending = 0;
        __atomic_add_fetch(&g_rs_checked, 1, __ATOMIC_RELAXED);
        const uint64_t got = ((uint64_t)ls_w(ctx, t_posa) << 32) | ls_w(ctx, t_posa + 4);
        const uint32_t o = t_out & (SPU_LS_SIZE - 1);
        if (got != t_pos || o + 32 > SPU_LS_SIZE || memcmp(&ctx->ls[o], t_expect, 32) != 0) {
            const unsigned long long n = __atomic_add_fetch(&g_rs_bad, 1, __ATOMIC_RELAXED);
            if (n <= 8) {
                int i = 0;
                while (i < 32 && o + i < SPU_LS_SIZE && ctx->ls[o + i] == t_expect[i]) i++;
                fprintf(stderr, "[fmod-native] resample MISMATCH #%llu out LS 0x%05X+%d pos %s\n",
                        n, o, i, got == t_pos ? "ok" : "differs");
            }
        }
        rs_report();
    }
    const uint32_t posa = ctx->gpr[12]._u32[0], stepa = ctx->gpr[22]._u32[0];
    const uint32_t in = ctx->gpr[15]._u32[0], out = ctx->gpr[14]._u32[0];
    const uint32_t rem = ctx->gpr[53]._u32[0] - ctx->gpr[44]._u32[0];
    if (rem == 0 || rem > (1u << 16)) return 0;
    if ((posa & 7) || (stepa & 7) || (in & 1) || (out & 3)) return 0;
    if (posa >= SPU_LS_SIZE || stepa >= SPU_LS_SIZE || out >= SPU_LS_SIZE) return 0;
    uint64_t pos = ((uint64_t)ls_w(ctx, posa) << 32) | ls_w(ctx, posa + 4);
    const uint64_t step = ((uint64_t)ls_w(ctx, stepa) << 32) | ls_w(ctx, stepa + 4);
    if (m == 2) {
        t_posa = posa; t_out = out; t_pos = pos;
        rs_iter(ctx, in, &t_pos, step, t_expect);
        t_pending = 1;
        return 0;
    }
    if (m != 1 || rem < 2) return 0;
    const uint32_t k = rem - 1;
    /* the output must not run into the position, the step or the samples it reads */
    if (out + 32u * k > SPU_LS_SIZE || ranges_overlap(out, 32u * k, posa, 8) || ranges_overlap(out, 32u * k, stepa, 8))
        return 0;
    {
        /* sample span: idx from pos to pos + 4k*step (step may be large; check the ends) */
        const uint64_t endp = pos + step * 4u * (uint64_t)k;
        const uint32_t i0 = (uint32_t)(pos >> 32), i1 = (uint32_t)(endp >> 32);
        if (i1 < i0) return 0;
        const uint64_t lo = (uint64_t)in + 4ull * i0, hi = (uint64_t)in + 4ull * i1 + 8;
        if (hi > SPU_LS_SIZE || ranges_overlap((uint32_t)lo, (uint32_t)(hi - lo), out, 32u * k)) return 0;
    }
    uint32_t o = out;
    for (uint32_t j = 0; j < k; j++, o += 32) rs_iter(ctx, in, &pos, step, &ctx->ls[o]);
    put_w(&ctx->ls[posa], (uint32_t)(pos >> 32));
    put_w(&ctx->ls[posa + 4], (uint32_t)pos);
    for (int s = 0; s < 4; s++) {
        ctx->gpr[14]._u32[s] += 32 * k;
        ctx->gpr[44]._u32[s] += k;
    }
    __atomic_add_fetch(&g_rs_iters, k, __ATOMIC_RELAXED);
    rs_report();
    return 0;   /* the lifted code runs the last iteration */
}

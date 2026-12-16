/* FMOD mixer SPU program (spu_33884ea3...), function 0x9B0's hottest loop natively:
 * 0xFD0-0x1374 mixes interleaved stereo float input into an 8-channel interleaved float
 * output, two frames per iteration:
 *     out[c] = fma(R, volR[c], fma(L, volL[c], out[c]))     c = 0..7
 * The lifted loop does it one float at a time; this does four channels per op with the very
 * same SPU float helpers (spu_fma -- exact, or the native round-toward-zero path when the
 * thread runs in that mode), which work lane by lane, so the results are the lifted ones.
 *
 * It runs all but the last iteration and leaves r46/r82/r83 where the lifted loop would; the
 * lifted code then runs the last one itself, so every other register ends as before.
 * HS_FMOD_NATIVE=1 native, =2 verify (each iteration's result computed here and compared
 * with what the lifted iteration wrote; port/ext/hs_fmod_native.cpp has the rest). */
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
    if (m < 0) { const char* e = getenv("HS_FMOD_NATIVE"); m = e ? atoi(e) : 0; }
    return m;
}

static inline u128 slot0_all(u128 v) { u128 r; r._u32[0] = r._u32[1] = r._u32[2] = r._u32[3] = v._u32[0]; return r; }
static inline u128 quad4(const spu_context* c, int a, int b, int d, int e)
{
    u128 r;
    r._u32[0] = c->gpr[a]._u32[0]; r._u32[1] = c->gpr[b]._u32[0];
    r._u32[2] = c->gpr[d]._u32[0]; r._u32[3] = c->gpr[e]._u32[0];
    return r;
}
static inline u128 ld_word_all(const spu_context* ctx, uint32_t a)
{
    const u128 q = spu_ls_read128(ctx, a);
    u128 r; const uint32_t w = q._u32[(a >> 2) & 3];
    r._u32[0] = r._u32[1] = r._u32[2] = r._u32[3] = w;
    return r;
}

/* one iteration (two frames) into out64 (as LS bytes would be after it), from LS */
static void mix8_iter(spu_context* ctx, uint32_t out, uint32_t in, int to_ls, uint8_t* out64)
{
    const u128 vl0 = quad4(ctx, 87, 95, 96, 97), vl1 = quad4(ctx, 98, 99, 100, 101);
    const u128 vr0 = quad4(ctx, 45, 88, 44, 43), vr1 = quad4(ctx, 42, 41, 40, 39);
    for (int f = 0; f < 2; f++) {
        const u128 L = ld_word_all(ctx, in + 8 * f), R = ld_word_all(ctx, in + 8 * f + 4);
        const uint32_t o = out + 32 * f;
        u128 a = spu_ls_read128(ctx, o), b = spu_ls_read128(ctx, o + 16);
        a = spu_fma(R, vr0, spu_fma(L, vl0, a));
        b = spu_fma(R, vr1, spu_fma(L, vl1, b));
        if (to_ls) {
            spu_ls_write128(ctx, o, a);
            spu_ls_write128(ctx, o + 16, b);
        } else {
            for (int i = 0; i < 4; i++) {
                const uint32_t wa = a._u32[i], wb = b._u32[i];
                uint8_t* p = out64 + 32 * f + 4 * i;
                p[0] = (uint8_t)(wa >> 24); p[1] = (uint8_t)(wa >> 16); p[2] = (uint8_t)(wa >> 8); p[3] = (uint8_t)wa;
                p += 16;
                p[0] = (uint8_t)(wb >> 24); p[1] = (uint8_t)(wb >> 16); p[2] = (uint8_t)(wb >> 8); p[3] = (uint8_t)wb;
            }
        }
    }
}

static HS_TLS uint32_t t_pending_out;
static HS_TLS int t_pending;
static HS_TLS uint8_t t_expect[64];
static unsigned long long g_mix_iters, g_mix_checked, g_mix_bad;

static void mix_report(void)
{
    static HS_TLS unsigned long long last;
    const unsigned long long n = __atomic_load_n(&g_mix_checked, __ATOMIC_RELAXED) +
                                 __atomic_load_n(&g_mix_iters, __ATOMIC_RELAXED);
    if (n - last < 200000) return;
    last = n;
    fprintf(stderr, "[fmod-native] mix8 loop: %llu native iterations, %llu verified, %llu mismatched\n",
            (unsigned long long)g_mix_iters, (unsigned long long)g_mix_checked, (unsigned long long)g_mix_bad);
}

/* hook at 0xFD0, the loop head */
int hs_native_fmod_mix8(spu_context* ctx, void (*lifted)(spu_context*))
{
    (void)lifted;
    const int m = mix_mode();
    if (!m) return 0;
    const uint32_t out = ctx->gpr[82]._u32[0], in = ctx->gpr[83]._u32[0];
    const uint32_t rem = ctx->gpr[59]._u32[0] - ctx->gpr[46]._u32[0];
    if ((out & 15) || (in & 3)) return 0;
    if (m == 2) {
        mix8_iter(ctx, out, in, 0, t_expect);
        t_pending_out = out;
        t_pending = 1;
        return 0;
    }
    if (m != 1 || rem < 2 || rem > (1u << 20)) return 0;
    const uint32_t k = rem - 1;
    uint32_t o = out, i = in;
    for (uint32_t j = 0; j < k; j++, o += 64, i += 16) mix8_iter(ctx, o, i, 1, NULL);
    for (int s = 0; s < 4; s++) {
        ctx->gpr[82]._u32[s] += 64 * k;
        ctx->gpr[83]._u32[s] += 16 * k;
        ctx->gpr[46]._u32[s] += k;
    }
    __atomic_add_fetch(&g_mix_iters, k, __ATOMIC_RELAXED);
    mix_report();
    return 0;   /* the lifted code runs the last iteration */
}

/* hook at 0x136C, after each lifted iteration: verify mode's check */
int hs_native_fmod_mix8_check(spu_context* ctx, void (*lifted)(spu_context*))
{
    (void)lifted;
    if (!t_pending) return 0;
    t_pending = 0;
    const uint32_t o = t_pending_out & (SPU_LS_SIZE - 1);
    __atomic_add_fetch(&g_mix_checked, 1, __ATOMIC_RELAXED);
    if (o + 64 <= SPU_LS_SIZE && memcmp(&ctx->ls[o], t_expect, 64) != 0) {
        const unsigned long long n = __atomic_add_fetch(&g_mix_bad, 1, __ATOMIC_RELAXED);
        if (n <= 8) {
            int i = 0;
            while (i < 64 && ctx->ls[o + i] == t_expect[i]) i++;
            fprintf(stderr, "[fmod-native] mix8 MISMATCH #%llu at LS 0x%05X+%d\n", n, o, i);
        }
    }
    mix_report();
    return 0;
}

/* FMOD mixer SPU program (spu_33884ea3...), the dot-product loop of function ~0x1580
 * (an FIR filter / convolution step) natively. Flight 63's PS5 profile of the mixer
 * in a 1-1 fight: the loop's two lifted blocks, 0x1640 (body) and 0x1660 (test), are
 * the hottest code in the program (7.5% + 1.9%). Each iteration is a separate trip
 * through the lifted block dispatch.
 *
 *   0x1640  a      r6, r4, r13          r13 = -4
 *           lqd    r2, 0(r5)
 *           lqx    r7, r4, r13
 *           rotqby r3, r2, r5           x = word at r5
 *           rotqby r2, r7, r6           y = word at r4 - 4
 *           ai r5,r5,4 ; fma r9, r3, r2, r9
 *   0x1660  cgt    r2, r84, r8 ; ai r4,r4,4 ; ai r8,r8,1 ; brnz r2, 0x1640
 *
 * (the test compares the OLD r8, then steps r4 and r8: at the test, the next body
 * reads x at r5 and y at the current r4)
 *
 * Hooked at the test (0x1660). With n body runs left (r84 - r8), all n run here on
 * the same full quads (all four lanes of r9, the very same SPU fma helper, so
 * round-toward-zero mode and every lane match), and the registers are left as the
 * lifted code has them when it comes to the test for the last time: r4, r5, r8
 * stepped in all four words, r9 the sum, and r2, r3, r6, r7 as the last body left
 * them. The lifted test then fails and takes the exit. (Until 2026-12-05 the last
 * body was left to the lifted code: three block hops and a second trip through this
 * hook for every pass of the outer loop, 2.9% of the mixer thread on flight 84.)
 * HS_FMOD_NATIVE=1 native, =2 verify (the whole loop predicted at its first test,
 * the lifted code runs it, the eight registers compared at its last test). */
#define SPU_FLOAT_RZ_IMAGE 1
#include "spu_context.h"
#include "spu_helpers.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define HS_TLS __declspec(thread)
#  define DOT_NOINLINE __declspec(noinline)
#else
#  define HS_TLS __thread
#  define DOT_NOINLINE __attribute__((noinline))
#endif

static int dot_mode(void)
{
    static int m = -1;
    if (m < 0) {
        const char* e = getenv("HS_FMOD_NATIVE");
        const char* d = getenv("HS_FMOD_DOT");   /* =0: this hook alone off (A/B timing) */
        m = (d && *d == '0') ? 0 : (e ? atoi(e) : 0);
    }
    return m;
}

static inline uint32_t ls_w(const uint8_t* ls, uint32_t a)
{
    a &= (SPU_LS_SIZE - 1) & ~3u;
    return ((uint32_t)ls[a] << 24) | ((uint32_t)ls[a + 1] << 16) | ((uint32_t)ls[a + 2] << 8) | ls[a + 3];
}
/* rotqby(lq(a), a) for a 4-aligned a: word j = the word at (a & ~15) + ((a + 4j) & 15) */
#if SPU_X86 && defined(__SSSE3__)
static inline u128 rot_load(const uint8_t* ls, uint32_t a)
{
    /* one load and one byte shuffle: the rotation by words and the byte order together */
    static const uint8_t k[4][16] = {
        {  3,  2,  1,  0,  7,  6,  5,  4, 11, 10,  9,  8, 15, 14, 13, 12 },
        {  7,  6,  5,  4, 11, 10,  9,  8, 15, 14, 13, 12,  3,  2,  1,  0 },
        { 11, 10,  9,  8, 15, 14, 13, 12,  3,  2,  1,  0,  7,  6,  5,  4 },
        { 15, 14, 13, 12,  3,  2,  1,  0,  7,  6,  5,  4, 11, 10,  9,  8 } };
    u128 r;
    const __m128i q = _mm_loadu_si128((const __m128i*)&ls[a & (SPU_LS_SIZE - 1) & ~15u]);
    _mm_storeu_si128((__m128i*)r._u8, _mm_shuffle_epi8(q, _mm_loadu_si128((const __m128i*)k[(a >> 2) & 3])));
    return r;
}
#else
static inline u128 rot_load(const uint8_t* ls, uint32_t a)
{
    u128 r;
    const uint32_t base = a & ~15u;
    for (int j = 0; j < 4; j++) r._u32[j] = ls_w(ls, base + ((a + 4u * (uint32_t)j) & 15u));
    return r;
}
#endif

static unsigned long long g_dot_iters, g_dot_checked, g_dot_bad;
static void dot_report(void)
{
    /* when the last line was printed: one for the program, not a thread-local (the mixer is one thread;
     * on the PS5 a thread-local read here was an emulated-TLS call per loop, flight 203) */
    static unsigned long long last;
    const unsigned long long n = __atomic_load_n(&g_dot_checked, __ATOMIC_RELAXED) +
                                 __atomic_load_n(&g_dot_iters, __ATOMIC_RELAXED);
    if (n - __atomic_load_n(&last, __ATOMIC_RELAXED) < 2000000) return;
    __atomic_store_n(&last, n, __ATOMIC_RELAXED);
    fprintf(stderr, "[fmod-native] dot loop: %llu native iterations, %llu loops verified, %llu mismatched\n",
            (unsigned long long)g_dot_iters, (unsigned long long)g_dot_checked, (unsigned long long)g_dot_bad);
}

/* the registers at the loop's last test */
typedef struct { u128 r2, r3, r4, r5, r6, r7, r8, r9; } DotEnd;
static const int k_reg[8] = { 2, 3, 4, 5, 6, 7, 8, 9 };

static inline void dot_run(const spu_context* ctx, uint32_t n, DotEnd* e)
{
    uint32_t x = ctx->gpr[5]._u32[0], y = ctx->gpr[4]._u32[0];
    u128 acc = ctx->gpr[9], vx = acc, vy = acc;
    for (uint32_t i = 0; i < n; i++, x += 4, y += 4) {
        vx = rot_load(ctx->ls, x);
        vy = rot_load(ctx->ls, y);
        acc = spu_fma(vx, vy, acc);
    }
    e->r9 = acc; e->r3 = vx; e->r2 = vy;
    for (int s = 0; s < 4; s++) {
        e->r4._u32[s] = ctx->gpr[4]._u32[s] + 4 * n;
        e->r5._u32[s] = ctx->gpr[5]._u32[s] + 4 * n;
        e->r8._u32[s] = ctx->gpr[8]._u32[s] + n;
        e->r6._u32[s] = e->r4._u32[s] + ctx->gpr[13]._u32[s];   /* a r6, r4, r13 in the last body */
    }
    e->r7 = spu_ls_read128(ctx, y - 4);                          /* lqx r7, r4, r13 in the last body */
}

/* mode 2 (check) only: the predicted end of the loop under way on this thread. Reached through a
 * function that is not inlined, so mode 1 never touches it (the compiler had moved the thread-local
 * lookup of t_pending to the top of the hook: an emulated-TLS call per loop on the PS5, flight 203) */
typedef struct { int pending; uint32_t r84; DotEnd end; } DotPend;
static HS_TLS DotPend t_dp;
static DOT_NOINLINE DotPend* dot_pend(void) { return &t_dp; }

/* hook at 0x1660, the loop test (entered before the first iteration and after each) */
int hs_native_fmod_dot(spu_context* ctx, void (*lifted)(spu_context*))
{
    (void)lifted;
    const int m = dot_mode();
    if (!m) return 0;
    const int32_t n = (int32_t)ctx->gpr[84]._u32[0] - (int32_t)ctx->gpr[8]._u32[0];   /* body runs left */
    DotPend* const dp = m == 2 ? dot_pend() : 0;
    if (m == 2 && dp->pending) {
        if (n > 0 && ctx->gpr[84]._u32[0] == dp->r84 &&
            dp->end.r5._u32[0] - ctx->gpr[5]._u32[0] == 4u * (uint32_t)n) return 0;      /* inside the predicted loop */
        dp->pending = 0;
        if (n <= 0) {
            const u128* e = &dp->end.r2;
            int bad = -1;
            for (int i = 0; i < 8 && bad < 0; i++)
                if (memcmp(&e[i], &ctx->gpr[k_reg[i]], sizeof(u128)) != 0) bad = k_reg[i];
            __atomic_add_fetch(&g_dot_checked, 1, __ATOMIC_RELAXED);
            if (bad >= 0) {
                const unsigned long long c = __atomic_add_fetch(&g_dot_bad, 1, __ATOMIC_RELAXED);
                if (c <= 8)
                    fprintf(stderr, "[fmod-native] dot MISMATCH #%llu: r%d %08X %08X %08X %08X expected %08X %08X %08X %08X\n", c, bad,
                            ctx->gpr[bad]._u32[0], ctx->gpr[bad]._u32[1], ctx->gpr[bad]._u32[2], ctx->gpr[bad]._u32[3],
                            e[bad - 2]._u32[0], e[bad - 2]._u32[1], e[bad - 2]._u32[2], e[bad - 2]._u32[3]);
            }
            dot_report();
            return 0;
        }
    }
    if (n <= 0 || n > (1 << 16)) return 0;
    if (ctx->gpr[13]._u32[0] != 0xFFFFFFFCu) return 0;
    if ((ctx->gpr[5]._u32[0] & 3) || (ctx->gpr[4]._u32[0] & 3)) return 0;
    if (m == 2) {
        dot_run(ctx, (uint32_t)n, &dp->end);
        dp->r84 = ctx->gpr[84]._u32[0];
        dp->pending = 1;
        return 0;
    }
    if (m != 1) return 0;
    DotEnd e;
    dot_run(ctx, (uint32_t)n, &e);
    ctx->gpr[2] = e.r2; ctx->gpr[3] = e.r3; ctx->gpr[4] = e.r4; ctx->gpr[5] = e.r5;
    ctx->gpr[6] = e.r6; ctx->gpr[7] = e.r7; ctx->gpr[8] = e.r8; ctx->gpr[9] = e.r9;
    __atomic_add_fetch(&g_dot_iters, (unsigned)n, __ATOMIC_RELAXED);
    dot_report();
    return 0;   /* the lifted test fails and takes the exit */
}

/* FMOD mixer SPU program (spu_33884ea3...), the 16-byte copy loop at 0x2448 as one
 * memmove.
 *
 *   0x2448  ai r12,r12,-16 ; lqd r2,0(r3) ; ai r3,r3,16 ; stqd r2,0(r6) ; ai r6,r6,16
 *   0x245C  clgti r2,r12,15 ; brnz r2, 0x2448
 *
 * scripts/spu_loop_fuse.py turns it into a native C loop (hs_fuse_copy16), but each
 * trip still costs ~50 cycles on the PS5: flight 76's profile of the mixer in a
 * chapter 2-1 fight has the loop at 6.5% of the FMOD SPU thread (~4.5M trips a
 * second), the largest single item. An lqd/stqd pair moves 16 LS bytes unchanged
 * (the word swaps cancel), so the n-1 trips the fused loop runs are one forward copy
 * of 16*(n-1) bytes between quadword-aligned addresses. memmove matches a forward
 * 16-byte loop whenever the destination does not start inside the source (a
 * destination inside it would re-read copied quads); that case, a range that wraps
 * the LS end, and the LS write diagnostics being on all take the fused loop.
 * Registers end as after those trips: r3, r6, r12 stepped in all four words, r2 the
 * last test. The lifted code runs the last trip and the exit, as with the fused loop.
 *
 * HS_COPY16_MEMMOVE=0: the fused loop only. =2: verify (the fused loop runs in place,
 * the memmove into a scratch buffer, and the two are compared). */
#define SPU_FLOAT_RZ_IMAGE 1
#include "spu_context.h"
#include "spu_helpers.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

int hs_fuse_copy16(spu_context* ctx, void (*lifted)(spu_context*));

static unsigned long long g_calls, g_bytes, g_fallback, g_checked, g_bad;

static void add_words(u128* r, uint32_t d)
{
    for (int i = 0; i < 4; i++) r->_u32[i] += d;
}

int hs_native_fmod_copy16(spu_context* ctx, void (*lifted)(spu_context*))
{
    static int m = -1;
    if (m < 0) { const char* e = getenv("HS_COPY16_MEMMOVE"); m = e ? atoi(e) : 1;
                 fprintf(stderr, "[fmod-native] copy16 memmove %s (HS_COPY16_MEMMOVE)\n",
                         m == 2 ? "VERIFY" : m ? "on" : "off"); }
    if (!m) return hs_fuse_copy16(ctx, lifted);
    const int64_t n = (int64_t)(ctx->gpr[12]._u32[0] >> 4);
    if (n < 2 || n > 65536) return hs_fuse_copy16(ctx, lifted);   /* its own bounds */
    const uint32_t len = (uint32_t)(n - 1) * 16u;
    const uint32_t src = ctx->gpr[3]._u32[0] & SPU_LS_MASK & ~15u;
    const uint32_t dst = ctx->gpr[6]._u32[0] & SPU_LS_MASK & ~15u;
    if (g_spu_ls_wdiag || (uint64_t)src + len > (uint64_t)SPU_LS_MASK + 1u ||
        (uint64_t)dst + len > (uint64_t)SPU_LS_MASK + 1u || (dst > src && dst < src + len)) {
        __atomic_add_fetch(&g_fallback, 1, __ATOMIC_RELAXED);
        return hs_fuse_copy16(ctx, lifted);
    }
    if (m == 2) {
        uint8_t* want = (uint8_t*)malloc(len);
        if (!want) return hs_fuse_copy16(ctx, lifted);
        memmove(want, &ctx->ls[src], len);
        const u128 r3 = ctx->gpr[3], r6 = ctx->gpr[6], r12 = ctx->gpr[12];
        hs_fuse_copy16(ctx, lifted);   /* the reference, in place (HS_FUSE_MODE/HS_FMOD_NATIVE=1) */
        u128 e3 = r3, e6 = r6, e12 = r12;
        add_words(&e3, len); add_words(&e6, len); add_words(&e12, (uint32_t)-(int32_t)len);
        const u128 e2 = spu_clgti(e12, 15);
        int bad = memcmp(&ctx->ls[dst], want, len) ? 1 :
                  memcmp(&e3, &ctx->gpr[3], 16) ? 3 : memcmp(&e6, &ctx->gpr[6], 16) ? 6 :
                  memcmp(&e12, &ctx->gpr[12], 16) ? 12 : memcmp(&e2, &ctx->gpr[2], 16) ? 2 : 0;
        free(want);
        __atomic_add_fetch(&g_checked, 1, __ATOMIC_RELAXED);
        if (bad && __atomic_add_fetch(&g_bad, 1, __ATOMIC_RELAXED) <= 8)
            fprintf(stderr, "[fmod-native] copy16 MISMATCH (%s %d) src 0x%05X dst 0x%05X len %u\n",
                    bad == 1 ? "bytes" : "r", bad, src, dst, len);
    } else {
        memmove(&ctx->ls[dst], &ctx->ls[src], len);
        add_words(&ctx->gpr[3], len);
        add_words(&ctx->gpr[6], len);
        add_words(&ctx->gpr[12], (uint32_t)-(int32_t)len);
        ctx->gpr[2] = spu_clgti(ctx->gpr[12], 15);
    }
    const unsigned long long c = __atomic_add_fetch(&g_calls, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_bytes, len, __ATOMIC_RELAXED);
    if ((c & 0xFFFFF) == 0)
        fprintf(stderr, "[fmod-native] copy16 memmove: %llu calls, %llu MB, %llu fallbacks, %llu verified, %llu mismatched\n",
                c, g_bytes >> 20, g_fallback, g_checked, g_bad);
    return 0;
}

/* ---- memset (0x2578): its two 16-byte store loops, each in one go ----
 *
 *   start on a quad boundary:            start inside a quad (after the first quad):
 *   0x25A0  ai r2,r2,-16                 0x2628  ai r4,r4,-16
 *           stqd r9,0(r7) ; ai r7,r7,16          stqd r9,0(r6) ; ai r6,r6,16
 *   0x25AC  brnz r2, 0x25A0              0x2634  clgti r2,r4,15 ; brnz r2, 0x2628
 *
 * r9 is the fill byte in all sixteen places. Each store is a trip through two lifted
 * blocks: flight 84's profile of the mixer in a 1-1 fight has 0x25A0 + 0x25AC at 2.4%
 * of the FMOD SPU thread. Hooked at the two tests: the stores the loop has left are
 * made here (the same spu_ls_write128 calls), the counter and the pointer end as the
 * loop leaves them in all four words, and the lifted test then falls through to the
 * tail. Left alone (the lifted loop runs) when the pointer is not on a quad boundary,
 * the range would wrap the end of local store, or the LS write diagnostics are on.
 *
 * With HS_FMOD_NATIVE (=2 verify: the end state is predicted at the first test, the
 * lifted loop runs, and the bytes and the two registers are compared at its last
 * test). HS_FMOD_SET=0 leaves the loops lifted. */
#if defined(_WIN32)
#  define HS_TLS __declspec(thread)
#else
#  define HS_TLS __thread
#endif

static int set_mode(void)
{
    static int m = -1;
    if (m < 0) {
        const char* e = getenv("HS_FMOD_NATIVE");
        const char* o = getenv("HS_FMOD_SET");
        m = (o && *o == '0') ? 0 : (e ? atoi(e) : 0);
    }
    return m;
}

static unsigned long long g_set_calls, g_set_bytes, g_set_checked, g_set_bad;
typedef struct { int on; uint32_t p, len; u128 val, cnt, ptr; } SetPending;
static HS_TLS SetPending t_set[2];

/* rc: the counter register, rp: the pointer register, len: the bytes the loop still stores */
static int set_loop(spu_context* ctx, int which, int rc, int rp, uint32_t len)
{
    const int m = set_mode();
    if (!m) return 0;
    if (m == 2 && t_set[which].on) {
        SetPending* pd = &t_set[which];
        if (len && pd->ptr._u32[0] - ctx->gpr[rp]._u32[0] == len) return 0;   /* inside the predicted loop */
        pd->on = 0;
        if (!len) {
            int bad = memcmp(&pd->cnt, &ctx->gpr[rc], 16) ? rc : memcmp(&pd->ptr, &ctx->gpr[rp], 16) ? rp :
                      memcmp(&pd->val, &ctx->gpr[9], 16) ? 9 : 0;
            for (uint32_t o = 0; o < pd->len && !bad; o += 16) {
                const u128 q = spu_ls_read128(ctx, pd->p + o);
                if (memcmp(&q, &pd->val, 16)) bad = 1;
            }
            __atomic_add_fetch(&g_set_checked, 1, __ATOMIC_RELAXED);
            if (bad && __atomic_add_fetch(&g_set_bad, 1, __ATOMIC_RELAXED) <= 8)
                fprintf(stderr, "[fmod-native] set16 MISMATCH (%s %d) loop %d at 0x%05X len %u\n",
                        bad == 1 ? "bytes" : "r", bad, which, pd->p, pd->len);
            return 0;
        }
    }
    if (!len) return 0;
    const uint32_t p = ctx->gpr[rp]._u32[0];
    if ((p & 15u) || p > SPU_LS_MASK || len > SPU_LS_MASK + 1u - p || g_spu_ls_wdiag) return 0;
    u128 cnt = ctx->gpr[rc], ptr = ctx->gpr[rp];
    add_words(&cnt, 0u - len);
    add_words(&ptr, len);
    if (m == 2) {
        SetPending* pd = &t_set[which];
        pd->on = 1; pd->p = p; pd->len = len; pd->val = ctx->gpr[9]; pd->cnt = cnt; pd->ptr = ptr;
    } else {
        const u128 v = ctx->gpr[9];
        for (uint32_t o = 0; o < len; o += 16) spu_ls_write128(ctx, p + o, v);
        ctx->gpr[rc] = cnt;
        ctx->gpr[rp] = ptr;
    }
    const unsigned long long c = __atomic_add_fetch(&g_set_calls, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_set_bytes, len, __ATOMIC_RELAXED);
    if ((c & 0x3FFFF) == 0)
        fprintf(stderr, "[fmod-native] set16: %llu loops, %llu MB, %llu verified, %llu mismatched\n",
                c, g_set_bytes >> 20, g_set_checked, g_set_bad);
    return 0;
}

/* hook at 0x25AC: r2 bytes left (a multiple of 16), r7 the pointer */
int hs_native_fmod_set16(spu_context* ctx, void (*lifted)(spu_context*))
{
    (void)lifted;
    const uint32_t n = ctx->gpr[2]._u32[0];
    if (n & 15u) return 0;
    return set_loop(ctx, 0, 2, 7, n);
}

/* hook at 0x2634: r4 bytes left (the loop runs while it is over 15), r6 the pointer */
int hs_native_fmod_set16b(spu_context* ctx, void (*lifted)(spu_context*))
{
    (void)lifted;
    return set_loop(ctx, 1, 4, 6, ctx->gpr[4]._u32[0] & ~15u);
}

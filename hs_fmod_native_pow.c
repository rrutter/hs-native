/* FMOD mixer SPU program (spu_33884ea3...), powf (function 0x10C78: sign and zero
 * handling around exp2(y * log2(|x|)): 0x10B90, which divides through 0x56A0, and
 * 0x10AC8). The MPEG decoder calls it for every sample it dequantizes (x^(4/3); the
 * table mpg123 uses for this would not fit in local store): about 140,000 calls a second
 * in a fight, 7-8% of the mixer's time in an ordinary audio block and twice that share
 * in the heavy ones.
 *
 * The arguments repeat: x is a small integer, y is 4/3, and the other three lanes of the
 * two registers hold neighbouring values of the same kind. 14 million calls of a 2-2 jar
 * fight had 22,000 distinct argument pairs (all four lanes of r3 and r4), and a
 * direct-mapped table of 65,536 entries answers 99.6% of them. So this remembers results
 * instead of rewriting the function: the first call with a given pair of registers runs
 * the lifted code and records what it left; later calls with the same pair replay it.
 *
 * What a call leaves, all of it replayed, so local store and the registers end exactly as
 * the lifted code leaves them:
 *   - r2..r9: functions of the two arguments only (recorded);
 *   - r0, r1, r80..r84 and every other register: as on entry (the function restores the
 *     ones it uses);
 *   - the stack frames of 0x10C78 and 0x10B90, sp = r1 on entry: the entry values of
 *     r80..r84, r0 and r1 in their save slots, r1 - 112 as 0x10B90's back chain, and four
 *     slots whose content depends on the arguments or is constant (recorded: 0x10B90's
 *     saves of the r80..r82 that 0x10C78 computed, and its saved link).
 * Nothing else is written: every store of the three functions is relative to r1, and
 * 0x10AC8 and 0x56A0 store nothing.
 *
 * HS_FMOD_NATIVE=1 on, =2 verify: every call runs the lifted code; where the table has
 * the answer, the registers and the stack window are predicted first and compared after
 * (all 128 registers, 0x120 bytes of stack), and every 64th such call compares all of
 * local store. HS_FMOD_POW=0 leaves the function alone. */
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

static inline void ls_put_w(uint8_t* ls, uint32_t a, uint32_t w)
{
    a &= (SPU_LS_SIZE - 1) & ~3u;
    ls[a] = (uint8_t)(w >> 24); ls[a + 1] = (uint8_t)(w >> 16); ls[a + 2] = (uint8_t)(w >> 8); ls[a + 3] = (uint8_t)w;
}
static inline void ls_put_q(uint8_t* ls, uint32_t a, const u128* q)
{
    a &= (SPU_LS_SIZE - 1) & ~15u;
    for (int i = 0; i < 4; i++) ls_put_w(ls, a + 4 * i, q->_u32[i]);
}

static int pow_mode(void)
{
    static int m = -1;
    if (m < 0) {
        const char* e = getenv("HS_FMOD_NATIVE");
        const char* o = getenv("HS_FMOD_POW");
        m = (o && *o == '0') ? 0 : (e ? atoi(e) : 0);
    }
    return m;
}

enum { POW_BITS = 16, POW_REGS = 8 /* r2..r9 */, POW_SLOTS = 4 };
/* the recorded stack slots, as offsets below the entry sp */
static const uint32_t k_slot[POW_SLOTS] = { 0x80u, 0x90u, 0xA0u, 0x60u };
typedef struct {
    uint64_t key[4];                 /* r3 and r4 on entry, all lanes */
    u128 regs[POW_REGS];             /* r2..r9 on return */
    uint8_t slot[POW_SLOTS][16];     /* local store bytes of the recorded slots */
    uint32_t used;
} PowEntry;
static PowEntry* g_tab;
static volatile char g_busy;         /* one thread at a time (there is one mixer); others take the lifted code */
static unsigned long long g_calls, g_hits, g_rejected, g_checked, g_bad, g_full;

static inline uint64_t mix64(uint64_t x)
{
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}

static void pow_report(void)
{
    if (g_calls % 4000000ull) return;
    fprintf(stderr, "[fmod-native] powf: %llu calls, %llu from the table (%.1f%%), %llu verified (%llu against all of local store), %llu mismatched, %llu left to the lifted code\n",
            g_calls, g_hits, 100.0 * (double)g_hits / (double)g_calls, g_checked, g_full, g_bad, g_rejected);
}

static void run_lifted(spu_context* ctx, void (*lifted)(spu_context*))
{
    const uint32_t ret = ctx->gpr[0]._u32[0];
    const uint32_t dr = ctx->drain_ret_pc;
    ctx->drain_ret_pc = ret;
    ctx->host_depth++;
    lifted(ctx);
    spu_drain_call(ctx, ret);
    ctx->host_depth--;
    ctx->drain_ret_pc = dr;
}

/* What a call with entry state `in` and recorded entry e leaves: the stack window in ls,
 * r2..r9 in gpr. */
static inline void pow_replay(uint8_t* ls, u128* gpr, const spu_context* in, const PowEntry* e)
{
    const uint32_t sp = in->gpr[1]._u32[0];
    /* 0x10C78's frame */
    ls_put_q(ls, sp - 0x10u, &in->gpr[80]);
    ls_put_q(ls, sp - 0x20u, &in->gpr[81]);
    ls_put_q(ls, sp - 0x30u, &in->gpr[82]);
    ls_put_q(ls, sp - 0x40u, &in->gpr[83]);
    ls_put_q(ls, sp - 0x50u, &in->gpr[84]);
    ls_put_q(ls, sp + 0x10u, &in->gpr[0]);
    ls_put_q(ls, sp - 0x70u, &in->gpr[1]);
    /* 0x10B90's back chain: r1 after `ai r1, r1, -112`, every lane */
    {
        u128 q;
        for (int i = 0; i < 4; i++) q._u32[i] = in->gpr[1]._u32[i] - 112u;
        ls_put_q(ls, sp - 0xC0u, &q);
    }
    for (int i = 0; i < POW_SLOTS; i++) memcpy(&ls[(sp - k_slot[i]) & (SPU_LS_SIZE - 1)], e->slot[i], 16);
    memcpy(&gpr[2], e->regs, sizeof e->regs);
}

/* Set while the holder of g_busy runs the lifted function, whose first line is this
 * hook again. A plain global, not a thread-local: on the PS5 a thread-local read is a
 * call, and this is read 140,000 times a second. Another thread that sees it set takes
 * the lifted code, as it would on g_busy. */
static volatile int g_inside;
static HS_TLS uint8_t* t_copy;
static HS_TLS spu_context* t_ctx;

/* hook at 0x10C78 */
int hs_native_fmod_pow(spu_context* ctx, void (*lifted)(spu_context*))
{
    const int m = pow_mode();
    if (!m || g_inside) return 0;
    const uint32_t sp = ctx->gpr[1]._u32[0];
    if ((sp & 15u) || sp < 0x200u || sp > SPU_LS_SIZE - 0x40u ||
        __atomic_exchange_n(&g_busy, 1, __ATOMIC_ACQUIRE)) {
        __atomic_add_fetch(&g_rejected, 1, __ATOMIC_RELAXED);
        return 0;
    }
    if (!g_tab) g_tab = (PowEntry*)calloc((size_t)1 << POW_BITS, sizeof(PowEntry));
    uint64_t k[4];
    memcpy(&k[0], &ctx->gpr[3], 16);
    memcpy(&k[2], &ctx->gpr[4], 16);
    PowEntry* e = &g_tab[mix64(k[0] ^ mix64(k[1] ^ mix64(k[2] ^ mix64(k[3])))) & ((1u << POW_BITS) - 1)];
    const int hit = e->used && e->key[0] == k[0] && e->key[1] == k[1] && e->key[2] == k[2] && e->key[3] == k[3];
    g_calls++;
    if (hit && m == 1) {
        g_hits++;
        pow_replay(ctx->ls, ctx->gpr, ctx, e);
        pow_report();
        __atomic_store_n(&g_busy, 0, __ATOMIC_RELEASE);
        return 1;
    }
    if (hit) {
        /* verify: predict, run, compare */
        enum { WIN_LO = 0x100, WIN_HI = 0x20 };
        const int full = (g_checked & 63) == 0;
        if (!t_ctx) t_ctx = (spu_context*)malloc(sizeof(spu_context));
        uint8_t win[WIN_LO + WIN_HI];
        memcpy(t_ctx->gpr, ctx->gpr, sizeof ctx->gpr);
        if (full) {
            if (!t_copy) t_copy = (uint8_t*)malloc(SPU_LS_SIZE);
            memcpy(t_copy, ctx->ls, SPU_LS_SIZE);
            pow_replay(t_copy, t_ctx->gpr, ctx, e);
        } else {
            /* the window alone, replayed in place on a scratch copy of it */
            static HS_TLS uint8_t* t_ls;
            if (!t_ls) t_ls = (uint8_t*)malloc(SPU_LS_SIZE);
            memcpy(&t_ls[sp - WIN_LO], &ctx->ls[sp - WIN_LO], WIN_LO + WIN_HI);
            pow_replay(t_ls, t_ctx->gpr, ctx, e);
            memcpy(win, &t_ls[sp - WIN_LO], sizeof win);
        }
        g_hits++;
        g_inside = 1;
        run_lifted(ctx, lifted);
        g_inside = 0;
        g_checked++;
        int bad = memcmp(t_ctx->gpr, ctx->gpr, sizeof ctx->gpr) != 0;
        if (full) { g_full++; bad |= memcmp(t_copy, ctx->ls, SPU_LS_SIZE) != 0; }
        else bad |= memcmp(win, &ctx->ls[sp - WIN_LO], sizeof win) != 0;
        if (bad && ++g_bad <= 8) {
            int r = 0;
            while (r < 128 && !memcmp(&t_ctx->gpr[r], &ctx->gpr[r], sizeof(u128))) r++;
            uint32_t i = 0;
            if (full) while (i < SPU_LS_SIZE && t_copy[i] == ctx->ls[i]) i++;
            else { while (i < sizeof win && win[i] == ctx->ls[sp - WIN_LO + i]) i++; i = i < sizeof win ? sp - WIN_LO + i : SPU_LS_SIZE; }
            fprintf(stderr, "[fmod-native] powf MISMATCH #%llu: first register r%d, first LS byte 0x%05X (sp 0x%05X, x %08X y %08X)\n",
                    g_bad, r, i, sp, (uint32_t)(k[0] & 0xFFFFFFFFu), (uint32_t)(k[2] & 0xFFFFFFFFu));
        }
    } else {
        g_inside = 1;
        run_lifted(ctx, lifted);
        g_inside = 0;
    }
    /* record what the lifted code left (a miss, or verify refreshing the same content) */
    memcpy(e->key, k, sizeof k);
    memcpy(e->regs, &ctx->gpr[2], sizeof e->regs);
    for (int i = 0; i < POW_SLOTS; i++) memcpy(e->slot[i], &ctx->ls[(sp - k_slot[i]) & (SPU_LS_SIZE - 1)], 16);
    e->used = 1;
    pow_report();
    __atomic_store_n(&g_busy, 0, __ATOMIC_RELEASE);
    return 1;   /* the lifted code already ran */
}

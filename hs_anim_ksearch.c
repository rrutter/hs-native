/* Hand-written key search for the soldier animation job (module 42D88E02, lift
 * jobmod_b2bca4270516_e0040), function 0x6940: 15% of the job's time on the PS5 in the
 * Dawn Siege barrage (flight 158 profile, 2026-12-11), about 4.7 ms of worker time a frame.
 *
 * What 0x6940 does, once per animation track ($14 tracks a call):
 *   - reads the track's 16-bit header index ($11, 2 bytes a track) and its 8-byte record
 *     ($8: bit offset of its first key, key count, offset of its key times);
 *   - takes the bits-per-key from the header table ($10, 12-byte entries; $12 when $10 is 0);
 *   - scans ALL the track's key times (one byte each, at $9 + offset; time = byte * $17 + $16)
 *     against the sample time $15, 16 at a time, and takes from the LAST group of 16 with
 *     any key earlier than the sample time: (its first such key) + (how many) - 1;
 *   - stores the times of that key and the next one ($3, $4: one word a track), the
 *     transfer-list entry for the two keys' packed data ($5: size, address) and the bit
 *     position inside it ($6), and adds the size up in $3 and the bit position in $7.
 *
 * Exactness:
 *   - integer work is plain arithmetic on the same 32-bit values;
 *   - a key time is cuflt + fma of a byte, by the SDK's own helpers (spu_helpers.h, this
 *     file is built with the lifted code's flags): 256 possible inputs for one ($16, $17)
 *     pair, so a table made by exactly those two operations, kept per thread;
 *   - the compare is the SDK's key order (spu__sf_key), which spu_fcgt is defined by;
 *   - the four stores of a track are whole 16-byte read-modify-writes, all four read before
 *     the first is written, in the lifted order ($3, $4, $6, $5);
 *   - the kernel runs every track but the LAST and then advances the arguments, so the
 *     native tree (the lifted statements) runs the last one and every register ends as in
 *     the lifted code; $3 and $7 are sums: $7 is advanced lane by lane, and the tree starts
 *     its $3 sum from *fix3 instead of 0 (lanes 1-3 follow key index 0, as in the lifted
 *     vectors).
 * It hands a track (and the rest) back to the tree when: an interrupt is pending, the
 * constant tables at 0x144A0 are not the ones this was written against, a key count is
 * above 0xFFF0 (the 16-bit index compare would wrap), or a store would land on those tables.
 *
 * HS_ANIM_KSEARCH=1 turns it on (default 0); HS_ANIM_KSEARCH_AB=<secs> alternates
 * ([ksearch-ab] on|off). Checked by HS_ANIM_NATIVE=2 (root 0x6940: every register and the
 * whole local store against the lifted function), on a PS5 flight by HS_ANIM_NATIVE_SPOT. */
#include "spu_context.h"
#include "spu_helpers.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#  define KS_TLS __declspec(thread)
#else
#  define KS_TLS __thread
#endif

static const uint8_t k_const[13 * 16] = {
    0x00,0x01,0x02,0x03,0x00,0x01,0x02,0x03,0x00,0x01,0x02,0x03,0x00,0x01,0x02,0x03,   /* 144A0 word 0 to all */
    0x00,0x01,0x02,0x03,0x10,0x11,0x12,0x13,0x00,0x01,0x02,0x03,0x10,0x11,0x12,0x13,   /* 144B0 */
    0x80,0x80,0x04,0x05,0x80,0x80,0x04,0x05,0x80,0x80,0x04,0x05,0x80,0x80,0x04,0x05,   /* 144C0 count */
    0x80,0x80,0x06,0x07,0x80,0x80,0x06,0x07,0x80,0x80,0x06,0x07,0x80,0x80,0x06,0x07,   /* 144D0 key-time offset */
    0x02,0x03,0x06,0x07,0x0a,0x0b,0x0e,0x0f,0x12,0x13,0x16,0x17,0x1a,0x1b,0x1e,0x1f,   /* 144E0 */
    0x04,0x05,0x04,0x05,0x04,0x05,0x04,0x05,0x04,0x05,0x04,0x05,0x04,0x05,0x04,0x05,   /* 144F0 */
    0x02,0x03,0x02,0x03,0x02,0x03,0x02,0x03,0x02,0x03,0x02,0x03,0x02,0x03,0x02,0x03,   /* 14500 */
    0x01,0x03,0x05,0x07,0x09,0x0b,0x0d,0x0f,0x11,0x13,0x15,0x17,0x19,0x1b,0x1d,0x1f,   /* 14510 */
    0x80,0x80,0x80,0x00,0x80,0x80,0x80,0x01,0x80,0x80,0x80,0x02,0x80,0x80,0x80,0x03,   /* 14520 */
    0x80,0x80,0x80,0x04,0x80,0x80,0x80,0x05,0x80,0x80,0x80,0x06,0x80,0x80,0x80,0x07,   /* 14530 */
    0x80,0x80,0x80,0x08,0x80,0x80,0x80,0x09,0x80,0x80,0x80,0x0a,0x80,0x80,0x80,0x0b,   /* 14540 */
    0x80,0x80,0x80,0x0c,0x80,0x80,0x80,0x0d,0x80,0x80,0x80,0x0e,0x80,0x80,0x80,0x0f,   /* 14550 */
    0x00,0x00,0x00,0x01,0x00,0x02,0x00,0x03,0x00,0x04,0x00,0x05,0x00,0x06,0x00,0x07,   /* 14560 */
};
#define KS_CONST_EA 0x144A0u

/* time of key byte b for one (scale, offset) pair, and its compare key */
typedef struct { uint32_t scale, off, valid; uint32_t t[256]; int32_t k[256]; } ks_tab;
#define KS_TABS 32u
static KS_TLS ks_tab* t_tabs;
static unsigned long long g_calls, g_tracks, g_left[4], g_builds;   /* no lock: approximate */
static int g_on = -1, g_ab;
static int g_ab_last = -1;

static inline u128 ks_splat(uint32_t v) { u128 r; r._u32[0] = r._u32[1] = r._u32[2] = r._u32[3] = v; return r; }

static const ks_tab* ks_table(uint32_t scale, uint32_t off)
{
    if (!t_tabs) { t_tabs = (ks_tab*)calloc(KS_TABS, sizeof(ks_tab)); if (!t_tabs) return NULL; }
    uint32_t h = scale * 0x9E3779B1u ^ off * 0x85EBCA77u; h ^= h >> 15;
    ks_tab* e = &t_tabs[h & (KS_TABS - 1)];
    if (e->valid && e->scale == scale && e->off == off) return e;
    const u128 s = ks_splat(scale), o = ks_splat(off);
    for (uint32_t b = 0; b < 256; b += 4) {
        u128 w; w._u32[0] = b; w._u32[1] = b + 1; w._u32[2] = b + 2; w._u32[3] = b + 3;
        const u128 r = spu_fma(spu_cuflt(w, 155), s, o);
        for (int i = 0; i < 4; i++) { e->t[b + i] = r._u32[i]; e->k[b + i] = (int32_t)spu__sf_key(r._u32[i]); }
    }
    e->scale = scale; e->off = off; e->valid = 1;
    __atomic_add_fetch(&g_builds, 1, __ATOMIC_RELAXED);
    return e;
}

static void ks_report(void)
{
    fprintf(stderr, "[anim-ksearch] calls %llu, tracks by hand %llu; handed back: interrupt pending %llu, tables differ %llu, "
                    "count too large %llu, store on the tables %llu; time tables built %llu\n",
            g_calls, g_tracks, g_left[0], g_left[1], g_left[2], g_left[3], g_builds);
}

static int ks_enabled(void)
{
    int on = g_on;
    if (__builtin_expect(on < 0, 0)) {
        const char* e = getenv("HS_ANIM_KSEARCH"); on = e ? atoi(e) != 0 : 0;
        e = getenv("HS_ANIM_KSEARCH_AB"); g_ab = e ? atoi(e) : 0;
        if (on) fprintf(stderr, "[anim-ksearch] hand-written key search of the animation job is on%s\n", g_ab > 0 ? " (in turns)" : "");
        g_on = on;
    }
    if (!on) return 0;
    if (g_ab > 0) {
        /* the clock is a system call on the PS5 (about 1 us): once in 256 calls a thread */
        static _Thread_local unsigned t_n;
        if ((t_n++ & 255u) && g_ab_last >= 0) return !__atomic_load_n(&g_ab_last, __ATOMIC_RELAXED);
        struct timespec ts;
#if defined(_WIN32)
        timespec_get(&ts, TIME_UTC);
#else
        clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
        const int w = (int)((ts.tv_sec / g_ab) & 1);          /* window 0 on, 1 off */
        if (__atomic_exchange_n(&g_ab_last, w, __ATOMIC_RELAXED) != w)
            fprintf(stderr, "[ksearch-ab] %s\n", w ? "off" : "on");
        if (w) return 0;
    }
    return 1;
}

/* For the dispatcher (hs_jobnt_anim.c): 0 = root 0x6940 stays the lifted function (the switch
 * is off, or this is an off turn), so that off is the path flown before this kernel. */
int hs_anim_ksearch_live(void) { return ks_enabled(); }

/* the 16 bytes at a, as the lifted pair of loads (shlqby / rotqmby) sees them: n of them */
static inline void ks_uload(const uint8_t* ls, uint32_t a, uint8_t* out, int n)
{
    const uint32_t q1 = a & 0x3FFF0u, q2 = (a + 16u) & 0x3FFF0u, o = a & 15u;
    for (int i = 0; i < n; i++) out[i] = (o + i < 16u) ? ls[q1 + o + i] : ls[q2 + o + i - 16u];
}
static inline void ks_put32(uint8_t* p, uint32_t v) { p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16); p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v; }

/* Called at the entry of 0x6940 in the native tree. Returns 1 when it ran tracks (the tree
 * then starts $3 from *fix3 instead of 0), 0 when it left everything to the tree. */
int hs_anim_k6940(spu_context* ctx, uint8_t* ls, u128* a3, u128* a4, u128* a5, u128* a6, u128* a7, u128* a8,
                  const u128* a9, const u128* a10, u128* a11, const u128* a12, const u128* a13, u128* a14,
                  const u128* a15, const u128* a16, const u128* a17, u128* fix3)
{
    if (!ks_enabled()) return 0;
    const uint32_t n = a14->_u32[0];
    if (n < 2) return 0;
    const unsigned long long c = __atomic_add_fetch(&g_calls, 1, __ATOMIC_RELAXED);
    if ((c & 0x3FFFFu) == 0 || c == 1000) ks_report();
    if (ctx->int_enable && (ctx->event_status & ctx->event_mask)) { __atomic_add_fetch(&g_left[0], 1, __ATOMIC_RELAXED); return 0; }
    if (memcmp(ls + KS_CONST_EA, k_const, sizeof k_const)) { __atomic_add_fetch(&g_left[1], 1, __ATOMIC_RELAXED); return 0; }
    const ks_tab* const tab = ks_table(a17->_u32[0], a16->_u32[0]);
    if (!tab) return 0;
    const int32_t tkey = (int32_t)spu__sf_key(a15->_u32[0]);

    uint32_t A = a3->_u32[0], B = a4->_u32[0], C = a5->_u32[0], D = a6->_u32[0];
    uint32_t rec = a8->_u32[0], ix = a11->_u32[0];
    const uint32_t kt_base = a9->_u32[0], hdr = a10->_u32[0], bits_default = a12->_u32[0], data_base = a13->_u32[0];
    uint32_t r7w0 = a7->_u32[0];
    uint32_t sum = 0, sum0 = 0;          /* sizes added to $3: lane 0, lanes 1-3 */
    uint32_t m = 0;
    for (; m + 1 < n; m++) {
        /* the lifted loop looks for a pending interrupt at each track: so does this */
        if (ctx->int_enable && (ctx->event_status & ctx->event_mask)) { __atomic_add_fetch(&g_left[0], 1, __ATOMIC_RELAXED); break; }
        /* header index: two bytes of the quad at ix, rotated */
        const uint32_t iq = ix & 0x3FFF0u, io = ix & 15u;
        const uint32_t v12 = (((uint32_t)ls[iq + io] << 8) | ls[iq + ((io + 1u) & 15u)]) * 12u;
        /* the track's record */
        uint8_t rb[8]; ks_uload(ls, rec, rb, 8);
        const uint32_t base_bits = ((uint32_t)rb[0] << 24) | ((uint32_t)rb[1] << 16) | ((uint32_t)rb[2] << 8) | rb[3];
        const uint32_t count = ((uint32_t)rb[4] << 8) | rb[5];
        const uint32_t ktoff = ((uint32_t)rb[6] << 8) | rb[7];
        if (count > 0xFFF0u) { __atomic_add_fetch(&g_left[2], 1, __ATOMIC_RELAXED); break; }
        /* bits per key */
        uint32_t bits = bits_default;
        if (hdr) {
            const uint32_t hq = (hdr + v12) & 0x3FFF0u, s = (v12 + 14u) & 15u;
            bits = ((((uint32_t)ls[hq + ((s + 2u) & 15u)]) << 8) | ls[hq + ((s + 3u) & 15u)]) & 0x1FFu;
        }
        const uint32_t two = bits + bits;
        /* the search: the last group of 16 with a key before the sample time */
        const uint32_t kt = ktoff + kt_base, al = kt & 15u;
        const uint32_t groups = count ? (count + 15u + al) >> 4 : 1u;
        uint32_t ki = 0;
        for (uint32_t g = 0; g < groups; g++) {
            const uint8_t* const q = ls + ((kt + 16u * g) & 0x3FFF0u);
            const uint32_t j0 = g ? 0u : al;                                   /* first position that is a key */
            const uint32_t kfirst = 16u * g + j0 - al;                         /* its key index */
            if (kfirst >= count) break;
            uint32_t jend = count - kfirst + j0; if (jend > 16u) jend = 16u;   /* one past the last key here */
            uint32_t mask = 0;
            for (uint32_t j = j0; j < jend; j++) mask |= (uint32_t)(tkey > tab->k[q[j]]) << (15u - j);
            if (mask) ki = 16u * g + (uint32_t)__builtin_clz(mask) - 16u - al + (uint32_t)__builtin_popcount(mask) - 1u;
        }
        /* the two key times */
        uint8_t kb[4]; ks_uload(ls, ki + kt, kb, 4);
        const uint32_t t0 = tab->t[kb[0]], t1 = tab->t[kb[1]];
        /* where the two keys' bits are */
        const uint32_t bo = bits * ki + base_bits;
        const uint32_t lo = (bo >> 3) & ~15u, hi = ((bo + two + 127u) >> 3) & ~15u;
        const uint32_t size = hi - lo;
        const uint32_t lo0 = (base_bits >> 3) & ~15u, hi0 = ((base_bits + two + 127u) >> 3) & ~15u;
        const uint32_t size0 = hi0 - lo0;
        /* the four stores: whole quads, all read first */
        const uint32_t qa = A & 0x3FFF0u, qb = B & 0x3FFF0u, qc = C & 0x3FFF0u, qd = D & 0x3FFF0u;
        if (qa - KS_CONST_EA < sizeof k_const || qb - KS_CONST_EA < sizeof k_const ||
            qc - KS_CONST_EA < sizeof k_const || qd - KS_CONST_EA < sizeof k_const) {
            __atomic_add_fetch(&g_left[3], 1, __ATOMIC_RELAXED); break;
        }
        uint8_t wa[16], wb[16], wc[16], wd[16];
        memcpy(wa, ls + qa, 16); memcpy(wb, ls + qb, 16); memcpy(wc, ls + qc, 16); memcpy(wd, ls + qd, 16);
        ks_put32(wa + (A & 0xCu), t0);
        ks_put32(wb + (B & 0xCu), t1);
        ks_put32(wd + (D & 0xCu), (bo & 127u) + r7w0);
        ks_put32(wc + (C & 8u), size); ks_put32(wc + (C & 8u) + 4, lo + data_base);
        memcpy(ls + qa, wa, 16); memcpy(ls + qb, wb, 16); memcpy(ls + qd, wd, 16); memcpy(ls + qc, wc, 16);
        A += 4; B += 4; C += 8; D += 4; rec += 8; ix += 2;
        r7w0 += size << 3;
        a7->_u32[1] += size0 << 3; a7->_u32[2] += size0 << 3; a7->_u32[3] += size0 << 3;
        sum += size; sum0 += size0;
    }
    if (!m) return 0;
    __atomic_add_fetch(&g_tracks, m, __ATOMIC_RELAXED);
    for (int i = 0; i < 4; i++) {
        a3->_u32[i] += 4u * m; a4->_u32[i] += 4u * m; a5->_u32[i] += 8u * m; a6->_u32[i] += 4u * m;
        a14->_u32[i] -= m;
    }
    a7->_u32[0] = r7w0;
    a8->_u32[0] = rec; a11->_u32[0] = ix;
    fix3->_u32[0] = sum; fix3->_u32[1] = fix3->_u32[2] = fix3->_u32[3] = sum0;
    return 1;
}

/* ------------------------------------------------------------------------------------------
 * Function 0x52C0, its middle loop by hand (2026-12-12; 7.5% of the job's time on the PS5,
 * flight 167 profile, half of it in this loop).
 *
 * What the loop does: $4 is a list of 16-bit joint numbers, one per track ($7 tracks); $3 is
 * a table of 32-bit words, already filled with -1 by the function's first loop. For track i:
 * table[joint[i]] = i. A negative joint number, or a place past the count in the last group,
 * goes to the table's last word ($8 - 1) instead. The lifted code does eight tracks a round
 * with byte shuffles (each store a whole 16-byte read-modify-write, pairs sharing a quad
 * handled by a select); the stores land in list order, so plain 4-byte stores in list order
 * leave the same bytes.
 *
 * Exactness:
 *   - place, validity and value are the lifted code's own 16-bit arithmetic (signed halfword
 *     compares, the shift by 2 kept to 16 bits, the value from $21's halfwords);
 *   - the kernel does every group of eight but the LAST and then advances $4, $21 and $38, so
 *     the lifted statements run the last group and every register ends as in the lifted code;
 *   - a group is handed back (it and the rest) when one of its stores would land on the joint
 *     list itself (the lifted code reads the next group's quad in the middle of a round) or on
 *     the module's shuffle tables, when an interrupt is pending, or when those tables are not
 *     the ones this was written against.
 *
 * HS_ANIM_K52C0=1 turns it on (default 0: root 0x52C0 stays the lifted function, as flown
 * before); HS_ANIM_K52C0_AB=<secs> alternates ([k52c0-ab] on|off). Checked by HS_ANIM_NATIVE=2
 * (root 0x52C0: every register and the whole local store against the lifted function). */
/* A 64-bit hash of guest bytes, eight at a time (FNV-style multiply, xorshift). Used to check that local
 * store holds the constants the hand-written code expects, without carrying a copy of them here. */
static inline uint64_t k52_hash(const uint8_t* p, unsigned n)
{
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned i = 0; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 0x100000001b3ull; h ^= h >> 29; }
    return h;
}
#define K52_CONST_LEN 176u   /* the job's constants at K52_CONST_EA (shuffle masks and small tables) */
#define K52_CONST_HASH 0x5a746c5eadb0a7d9ull
#define K52_CONST_EA 0x13F60u
static unsigned long long g52_calls, g52_groups, g52_left[3];   /* no lock: approximate */
static int g52_on = -1, g52_ab, g52_ab_last = -1;

static void k52_report(void)
{
    fprintf(stderr, "[anim-k52c0] calls %llu, groups of eight by hand %llu; handed back: interrupt pending %llu, "
                    "tables differ %llu, store on the list or the tables %llu\n",
            g52_calls, g52_groups, g52_left[0], g52_left[1], g52_left[2]);
}

static int k52_enabled(void)
{
    int on = g52_on;
    if (__builtin_expect(on < 0, 0)) {
        const char* e = getenv("HS_ANIM_K52C0"); on = e ? atoi(e) != 0 : 0;
        e = getenv("HS_ANIM_K52C0_AB"); g52_ab = e ? atoi(e) : 0;
        if (on) fprintf(stderr, "[anim-k52c0] hand-written joint table loop of the animation job is on%s\n", g52_ab > 0 ? " (in turns)" : "");
        g52_on = on;
    }
    if (!on) return 0;
    if (g52_ab > 0) {
        static _Thread_local unsigned t_n;             /* the clock: once in 64 calls a thread */
        if ((t_n++ & 63u) && g52_ab_last >= 0) return !__atomic_load_n(&g52_ab_last, __ATOMIC_RELAXED);
        struct timespec ts;
#if defined(_WIN32)
        timespec_get(&ts, TIME_UTC);
#else
        clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
        const int w = (int)((ts.tv_sec / g52_ab) & 1);        /* window 0 on, 1 off */
        if (__atomic_exchange_n(&g52_ab_last, w, __ATOMIC_RELAXED) != w)
            fprintf(stderr, "[k52c0-ab] %s\n", w ? "off" : "on");
        if (w) return 0;
    }
    return 1;
}

/* For the dispatcher (hs_jobnt_anim.c): 0 = root 0x52C0 stays the lifted function. */
int hs_anim_k52c0_live(void) { return k52_enabled(); }

/* Called in the native tree of 0x52C0 right after `if ($38 == 0) goto 0x5548`, before the
 * loop's lead-in. a38 = groups of eight to do, a21 = the track numbers of the group before
 * the first (halfwords), a4 = the joint list. */
void hs_anim_k52c0(spu_context* ctx, uint8_t* ls, const u128* a3, u128* a4, const u128* a7, const u128* a8,
                   u128* a21, u128* a38)
{
    if (!k52_enabled()) return;
    const uint32_t G = a38->_u32[0];
    if (G < 2) return;
    const unsigned long long c = __atomic_add_fetch(&g52_calls, 1, __ATOMIC_RELAXED);
    if ((c & 0xFFFFFu) == 0 || c == 1000) k52_report();
    if (ctx->int_enable && (ctx->event_status & ctx->event_mask)) { __atomic_add_fetch(&g52_left[0], 1, __ATOMIC_RELAXED); return; }
    if (k52_hash(ls + K52_CONST_EA, K52_CONST_LEN) != K52_CONST_HASH) { __atomic_add_fetch(&g52_left[1], 1, __ATOMIC_RELAXED); return; }
    const uint32_t tab = a3->_u32[0], idx = a4->_u32[0];
    if ((tab | idx) & 15u) return;                              /* the function stops on these before it gets here */
    const int16_t n16 = (int16_t)a7->_u32[0];                   /* the count, as the halfword compare sees it */
    const uint32_t dflt = (uint16_t)((a8->_u32[0] - 1u) << 2);  /* the table's last word */
    uint16_t h[8];
    for (int j = 0; j < 8; j++) h[j] = (uint16_t)(a21->_u32[j >> 1] >> ((j & 1) ? 0 : 16));
    /* the joint list the lifted code will still read: one quad a group and one past the last */
    const uint32_t ilo = idx & 0x3FFF0u, ilen = 16u * (G + 1u);
    uint32_t g = 0;
    for (; g + 1 < G; g++) {
        if (ctx->int_enable && (ctx->event_status & ctx->event_mask)) { __atomic_add_fetch(&g52_left[0], 1, __ATOMIC_RELAXED); break; }
        const uint8_t* const q = ls + ((idx + 16u * g) & 0x3FFF0u);
        uint32_t ad[8], val[8]; int bad = 0;
        for (int j = 0; j < 8; j++) {
            const uint16_t s = (uint16_t)(((uint32_t)q[2 * j] << 8) | q[2 * j + 1]);
            const uint16_t v = (uint16_t)(h[j] + 8u * (g + 1u));
            const uint32_t off = (n16 > (int16_t)v && (int16_t)s > -1) ? (uint16_t)(s << 2) : dflt;
            const uint32_t a = (tab + (off & 0xFFF0u)) & 0x3FFF0u;
            if (((a - ilo) & 0x3FFFFu) < ilen || a - K52_CONST_EA < K52_CONST_LEN) bad = 1;
            ad[j] = a + (off & 0xCu); val[j] = v;
        }
        if (bad) { __atomic_add_fetch(&g52_left[2], 1, __ATOMIC_RELAXED); break; }
        for (int j = 0; j < 8; j++) ks_put32(ls + ad[j], val[j]);
    }
    if (!g) return;
    __atomic_add_fetch(&g52_groups, g, __ATOMIC_RELAXED);
    for (int i = 0; i < 4; i++) {
        a4->_u32[i] += 16u * g; a38->_u32[i] -= g;
        const uint32_t w = a21->_u32[i];
        a21->_u32[i] = ((uint32_t)(uint16_t)((w >> 16) + 8u * g) << 16) | (uint16_t)(w + 8u * g);
    }
}

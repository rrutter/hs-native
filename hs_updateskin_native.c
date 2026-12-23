/* updateskin (job module 42709A02, jobmod_1c523b916040_e1AD0): its main as native C.
 *
 * What the job does (read from the module, 2026-12-04; docs/spu_roles.md):
 *   main(r3 = p, the job's parameter block in LS after the runtime's fix-ups)
 *     count = u16 at p+2 (models), table = word(p+0x10) & 0x07FFFFFF (LS), 16 B per model:
 *       +0 n bones, +4 EA of n bind matrices (64 B each), +8 EA of the bone records
 *       (n*160 B are fetched; record i is the 48 B at +48i), +12 EA of the output.
 *     per model:
 *       J(rec): rec+0x28 = joint index, or -1:
 *         index: header EA = word(rec+0x20); joints = word(header+0x1C); J = 64 B at joints+64*index
 *         -1:    J = the 64 B at word(rec+0x10) + 0x30
 *       M = inverse of the rigid root transform J(record 0):
 *         rows 0..2 = columns 0..2 of J with w = 0 (fm by {1,1,1,0}),
 *         row 3 = (-t.x*M0 - t.y*M1 - t.z*M2) * {1,1,1,0} + {0,0,0,1}   (fma chain)
 *       per bone i: C = B_i x J(rec_i), D = C x M (row vectors: each row is an fma chain
 *       over the other matrix's rows, starting from +0), out_i = D transposed, rows 0..2
 *       (48 B), PUT n*48 B to the output EA.
 *   The lifted job does this with ~50 DMA transfers and thousands of lifted-block
 *   dispatches per model (a header and a joint GET per bone). Here: direct reads of
 *   guest memory, the same float helpers in the same order (this file is built with the
 *   job modules' own flags), and the same PUTs through the MFC channels.
 *
 * Hooked at main's entry (0x45F8; scripts/spu_native_hooks.py). Returns 1 after doing
 * all of main (the lifted code then returns to main's caller, as main's own `bi $r0`
 * would); 0 to run the lifted main (switch off, verify mode, or a case not handled:
 * nothing is written before that decision).
 * HS_SKIN_NATIVE=1 native, =2 verify (native computes, the lifted main runs, and right
 * after the job its outputs are compared byte for byte with the prediction), 0/unset off. */
#include "spu_context.h"
#include "spu_helpers.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_MSC_VER)
#  include <intrin.h>
#else
#  include <x86intrin.h>
#endif

#if defined(_WIN32)
#  define HS_TLS __declspec(thread)
#else
#  define HS_TLS __thread
#endif

extern uint8_t* vm_base;
extern void (*volatile g_wwsjob_after_job)(spu_context*, uint32_t module_sig);
void spu_wrch(spu_context* ctx, uint32_t channel, u128 value);

#define US_SIG        0x42709A02u
#define US_MAX_BONES  200u            /* the lifted job's buffers: 12800/64, 32000/160, 9600/48 */
#define US_MAX_MODELS 256u
#define US_SCRATCH    0x7000u         /* LS staging for the PUTs (the job's own buffer area) */

static int us_mode(void)
{
    static int m = -1;
    if (m < 0) { const char* e = getenv("HS_SKIN_NATIVE"); m = e ? atoi(e) : 0; }
    return m;
}

/* Reads only inside plain guest main memory. Anything else (an EA the DMA engine maps
 * specially: RSX memory, an SPU's local store, ...) or a wild pointer sets *bad (the job's
 * own bad_ea, a local of compute(); a thread-local before flight 204, which on the PS5 cost
 * an emulated-TLS call at the top of every ldq() and joint(): 4 M a second in 5-1, flight 203),
 * and the whole job falls back to the lifted main, which DMAs it as it always has. */
#define US_EA_LO 0x00010000u
#define US_EA_HI 0x30000000u
static inline uint32_t rd32(uint32_t ea, uint32_t* bad)
{
    if (__builtin_expect(ea < US_EA_LO || ea > US_EA_HI - 4u, 0)) { if (!*bad) *bad = ea | 1u; return 0; }
    const uint8_t* p = vm_base + ea;
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static inline u128 ldq(uint32_t ea, uint32_t* bad)
{
    u128 v;
    for (int i = 0; i < 4; i++) v._u32[i] = rd32(ea + 4u * (uint32_t)i, bad);
    return v;
}
static inline u128 splat(u128 v, int i)
{
    u128 r;
    r._u32[0] = r._u32[1] = r._u32[2] = r._u32[3] = v._u32[i];
    return r;
}
static inline u128 qzero(void) { u128 z; memset(&z, 0, sizeof z); return z; }

/* one row (4 lanes) times a 4x4: ((((0 + r.x*m0) + r.y*m1) + r.z*m2) + r.w*m3) */
static inline u128 rowmul(u128 r, const u128 m[4])
{
    u128 a = spu_fma(splat(r, 0), m[0], qzero());
    a = spu_fma(splat(r, 1), m[1], a);
    a = spu_fma(splat(r, 2), m[2], a);
    return spu_fma(splat(r, 3), m[3], a);
}

static inline void joint(uint32_t rec, u128 j[4], uint32_t* bad)
{
    const uint32_t idx = rd32(rec + 0x28, bad);
    uint32_t ea;
    if (idx == 0xFFFFFFFFu) ea = rd32(rec + 0x10, bad) + 0x30u;
    else ea = rd32(rd32(rec + 0x20, bad) + 0x1C, bad) + idx * 64u;
    for (int k = 0; k < 4; k++) j[k] = ldq(ea + 16u * (uint32_t)k, bad);
}

/* ---- prediction / output buffer (per worker thread) ---- */
typedef struct { uint32_t ea, bytes, off; } us_out;
static HS_TLS us_out t_out[US_MAX_MODELS];
static HS_TLS uint32_t t_nout;
static HS_TLS uint8_t* t_buf;   /* US_MAX_MODELS * US_MAX_BONES * 48 B, per worker, on first use */
static HS_TLS int t_pending;

static HS_TLS unsigned long long t_t0;
static unsigned long long g_tjobs, g_tticks;   /* timed jobs (modes 1 and 3): hook entry to job end */
static unsigned long long g_jobs, g_models, g_bones, g_checked, g_bad, g_fallback;

static void report(void)
{
    static HS_TLS unsigned long long last;
    const unsigned long long n = __atomic_load_n(&g_jobs, __ATOMIC_RELAXED);
    if (n - last < 2000) return;
    last = n;
    const unsigned long long tj = __atomic_load_n(&g_tjobs, __ATOMIC_RELAXED);
    fprintf(stderr, "[skin-native] %llu jobs, %llu models, %llu bones; verified %llu jobs, %llu mismatched; %llu fell back; main %.0f kcycles a job\n",
            g_jobs, g_models, g_bones, g_checked, g_bad, g_fallback, tj ? (double)g_tticks / (double)tj / 1000.0 : 0.0);
}

static void put_be32(uint8_t* p, uint32_t v) { p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16); p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v; }

/* Compute every model's output into t_buf. 0 if the job has a shape the lifted code
 * would treat differently (then nothing has been written anywhere). */
static int compute(spu_context* ctx, uint32_t p)
{
    static const uint32_t k_w0[4] = {0x3F800000u, 0x3F800000u, 0x3F800000u, 0};   /* {1,1,1,0} at 0x5C30 */
    static const uint32_t k_id[4] = {0, 0, 0, 0x3F800000u};                        /* {0,0,0,1} at 0x5C40 */
    u128 w0, id;
    memcpy(w0._u32, k_w0, 16); memcpy(id._u32, k_id, 16);
    const uint32_t count = spu_ls_read32(ctx, p) & 0xFFFFu;   /* u16 at p+2 */
    const uint32_t table = spu_ls_read32(ctx, p + 0x10) & 0x07FFFFFFu;
    if (count > US_MAX_MODELS || (table & 3u)) return 0;
    if (!t_buf && !(t_buf = (uint8_t*)malloc((size_t)US_MAX_MODELS * US_MAX_BONES * 48u))) return 0;
    uint32_t off = 0, bones = 0;
    t_nout = 0;
    uint32_t bad_ea = 0;
    for (uint32_t k = 0; k < count; k++) {
        const uint32_t e = table + 16u * k;
        const uint32_t n = spu_ls_read32(ctx, e), bind = spu_ls_read32(ctx, e + 4),
                       recs = spu_ls_read32(ctx, e + 8), out = spu_ls_read32(ctx, e + 12);
        if (n == 0) continue;                               /* the lifted job PUTs 0 bytes */
        if (n > US_MAX_BONES || ((bind | recs | out) & 15u)) return 0;
        if (out < US_EA_LO || out > US_EA_HI - n * 48u) return 0;
        u128 j[4], m[4];
        joint(recs, j, &bad_ea);                                     /* the root: record 0 */
        /* columns 0..2 of J (lanes: J0, J1, J2, J3 of that column) times {1,1,1,0} */
        for (int c = 0; c < 3; c++) {
            u128 col;
            for (int r = 0; r < 4; r++) col._u32[r] = j[r]._u32[c];
            m[c] = spu_fm(col, w0);
        }
        u128 nt;                                            /* -t: the sign bit of every lane of J3 flipped */
        for (int l = 0; l < 4; l++) nt._u32[l] = j[3]._u32[l] ^ 0x80000000u;
        u128 t = spu_fma(splat(nt, 0), m[0], qzero());
        t = spu_fma(splat(nt, 1), m[1], t);
        t = spu_fma(splat(nt, 2), m[2], t);
        m[3] = spu_fma(t, w0, id);
        uint8_t* o = t_buf + off;
        for (uint32_t i = 0; i < n; i++) {
            u128 b[4], c[4], d[4];
            for (int r = 0; r < 4; r++) b[r] = ldq(bind + 64u * i + 16u * (uint32_t)r, &bad_ea);
            joint(recs + 48u * i, j, &bad_ea);
            for (int r = 0; r < 4; r++) c[r] = rowmul(b[r], j);
            for (int r = 0; r < 4; r++) d[r] = rowmul(c[r], m);
            for (int q = 0; q < 3; q++)                     /* transposed: quad q = lane q of D0..D3 */
                for (int r = 0; r < 4; r++) put_be32(o + 48u * i + 16u * (uint32_t)q + 4u * (uint32_t)r, d[r]._u32[q]);
        }
        if (bad_ea) {
            static int nlog = 0;
            if (nlog++ < 8) fprintf(stderr, "[skin-native] model %u of %u (n %u, records 0x%08X): read outside main memory (0x%08X): lifted job runs instead\n",
                                    k, count, n, recs, bad_ea & ~1u);
            return 0;
        }
        t_out[t_nout].ea = out; t_out[t_nout].bytes = n * 48u; t_out[t_nout].off = off; t_nout++;
        off += n * 48u;
        bones += n;
    }
    __atomic_add_fetch(&g_models, t_nout, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_bones, bones, __ATOMIC_RELAXED);
    return 1;
}

static void wrch(spu_context* ctx, uint32_t ch, uint32_t v)
{
    u128 x; memset(&x, 0, sizeof x); x._u32[0] = v;
    spu_wrch(ctx, ch, x);
}

/* the outputs, through the MFC (so DMA logs, captures and coherence see them) */
static void put_all(spu_context* ctx)
{
    for (uint32_t k = 0; k < t_nout; k++) {
        memcpy(ctx->ls + US_SCRATCH, t_buf + t_out[k].off, t_out[k].bytes);
        wrch(ctx, MFC_LSA, US_SCRATCH);
        wrch(ctx, MFC_EAH, 0);
        wrch(ctx, MFC_EAL, t_out[k].ea);
        wrch(ctx, MFC_Size, t_out[k].bytes);
        wrch(ctx, MFC_TagID, 1);
        wrch(ctx, MFC_Cmd, 0x20);   /* PUT */
    }
}

static void after_job(spu_context* ctx, uint32_t sig)
{
    (void)ctx;
    if (sig == US_SIG && t_t0) {
        __atomic_add_fetch(&g_tticks, __rdtsc() - t_t0, __ATOMIC_RELAXED);
        __atomic_add_fetch(&g_tjobs, 1, __ATOMIC_RELAXED);
        t_t0 = 0;
    }
    if (sig != US_SIG || !t_pending) return;
    t_pending = 0;
    __atomic_add_fetch(&g_checked, 1, __ATOMIC_RELAXED);
    for (uint32_t k = 0; k < t_nout; k++) {
        const uint8_t* got = vm_base + t_out[k].ea;
        const uint8_t* exp = t_buf + t_out[k].off;
        if (memcmp(got, exp, t_out[k].bytes) == 0) continue;
        uint32_t b = 0;
        while (b < t_out[k].bytes && got[b] == exp[b]) b++;
        const unsigned long long nb = __atomic_add_fetch(&g_bad, 1, __ATOMIC_RELAXED);
        if (nb <= 12) {
            const uint32_t w = b & ~3u;
            uint32_t bad_unused = 0;     /* the report's own read: a bad address just prints 0, as before */
            fprintf(stderr, "[skin-native] MISMATCH #%llu: model %u of %u, EA 0x%08X, bone %u quad %u lane %u: lifted %08X native %08X\n",
                    nb, k, t_nout, t_out[k].ea, w / 48u, (w % 48u) / 16u, (w % 16u) / 4u,
                    rd32(t_out[k].ea + w, &bad_unused), (uint32_t)exp[w] << 24 | (uint32_t)exp[w + 1] << 16 | (uint32_t)exp[w + 2] << 8 | exp[w + 3]);
        }
        break;
    }
}

int hs_native_updateskin(spu_context* ctx, void (*lifted)(spu_context*))
{
    (void)lifted;
    const int m = us_mode();
    if (!m) return 0;
    if (!g_wwsjob_after_job) g_wwsjob_after_job = after_job;
    __atomic_add_fetch(&g_jobs, 1, __ATOMIC_RELAXED);
    if (m == 3) { t_t0 = __rdtsc(); report(); return 0; }   /* the lifted main, timed */
    if (m == 1) t_t0 = __rdtsc();
    if (!compute(ctx, ctx->gpr[3]._u32[0] & SPU_LS_MASK)) {
        __atomic_add_fetch(&g_fallback, 1, __ATOMIC_RELAXED);
        report();
        return 0;
    }
    if (m == 2) {
        t_pending = 1;
        report();
        return 0;
    }
    put_all(ctx);
    report();
    return 1;
}

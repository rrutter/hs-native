/* Cloth solver 0x4138, eight constraints of ONE flag at a time (included by hs_flags_x4.c). HS_FLAGS_WAVE=1.
 *
 * The solver goes through a flag's constraints one after the other, and the next one usually touches a point the one
 * before moved, so hs_flags_4138_hand waits out the whole arithmetic for each. But a constraint depends only on the
 * earlier ones that share a point with it: a banner of 1,512 constraints on 280 points has only 253 such steps (measured
 * 2026-12-23, run/scratch/clothdepth.py). Constraints that share no point give the same result in any order, so the list
 * is packed once per cloth shape into groups of up to eight that share none, every constraint in a later group than each
 * earlier one it shares a point with. A group is computed in 256-bit registers with the hand solver's operations in the
 * hand solver's order (multiply, then add, as separate roundings; checked in both builds' object code), so each lane
 * gives the same bits. The returned error is a maximum, which does not depend on the order. A group that is not full
 * repeats its first constraint: same inputs, same results, stored twice.
 *
 * The points are worked on in a byte-swapped copy and written back at the end. A flag whose points overlap the inputs,
 * or with an unexpected alignment, or a constraint of a point with itself, goes to the hand solver instead.
 * A narrow cloth (Raven King's: 1.4 constraints a group) is quicker four flags side by side in the hand solver: with
 * more than one flag in hand, only flags of 2.5 constraints a group or more come here, the others go there.
 *   HS_FLAGS_WAVE_AB=<secs>  this solver and the old way in turns ("[flags-wave] on|off")
 * HS_FLAGS_X4TEST and HS_FLAGS_X4=3 compare whatever solver is on with the native tree. */
#include <immintrin.h>
#define WV_SHAPES 512            /* each banner has its own rest lengths, so its own entry (about 30 KB) */
#define WV_PTS 1024u
#define WV_I static inline __attribute__((always_inline))
typedef struct { uint8_t* key; uint64_t hash; uint32_t n, ng, maxpt; int bad; uint16_t* ia; uint16_t* ib; float* rest; } WvShape;
static WvShape* g_wv_shape[WV_SHAPES];
static int g_wv_ns, g_wv_lock, g_wv_on, g_wv_secs;
static unsigned long long g_wv_flags, g_wv_back;

static inline uint64_t wv_hash(const uint8_t* key, uint32_t n)       /* 16 samples; the full comparison decides */
{
    uint64_t h = n * 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0; i < 16; i++) { uint64_t v; memcpy(&v, key + 8u * (i * n / 16u), 8); h = (h ^ v) * 0x100000001B3ull; h ^= h >> 29; }
    return h;
}
static WvShape* wv_build(const uint8_t* key, uint32_t n)
{
    WvShape* s = (WvShape*)calloc(1, sizeof *s);
    uint32_t* last = (uint32_t*)calloc(65536, 4);                 /* the group after the last one that touches the point */
    uint8_t* fill = (uint8_t*)calloc(n + 1, 1);
    if (!s || !last || !fill) { free(s); free(last); free(fill); return NULL; }
    s->key = (uint8_t*)malloc(8u * n); s->n = n;
    s->ia = (uint16_t*)malloc(16u * n); s->ib = (uint16_t*)malloc(16u * n); s->rest = (float*)malloc(32u * n);   /* at worst n groups */
    if (!s->key || !s->ia || !s->ib || !s->rest) abort();
    memcpy(s->key, key, 8u * n);
    for (uint32_t k = 0; k < n; k++) {
        const uint8_t* c = key + 8u * k;
        const uint32_t a = ((uint32_t)c[0] << 8) | c[1], b = ((uint32_t)c[2] << 8) | c[3];
        uint32_t r; memcpy(&r, c + 4, 4); r = __builtin_bswap32(r);
        if (a == b) s->bad = 1;
        if (a > s->maxpt) s->maxpt = a;
        if (b > s->maxpt) s->maxpt = b;
        uint32_t g = last[a] > last[b] ? last[a] : last[b];
        while (fill[g] == 8) g++;                                  /* g <= k always: at most one new group a constraint */
        const uint32_t at = 8u * g + fill[g]++;
        s->ia[at] = (uint16_t)a; s->ib[at] = (uint16_t)b; memcpy(&s->rest[at], &r, 4);
        last[a] = last[b] = g + 1;
        if (g + 1 > s->ng) s->ng = g + 1;
    }
    if (s->maxpt >= WV_PTS) s->bad = 1;
    for (uint32_t g = 0; g < s->ng; g++)
        for (uint32_t l = fill[g]; l < 8; l++) { s->ia[8 * g + l] = s->ia[8 * g]; s->ib[8 * g + l] = s->ib[8 * g]; s->rest[8 * g + l] = s->rest[8 * g]; }
    s->ia = (uint16_t*)realloc(s->ia, 16u * s->ng); s->ib = (uint16_t*)realloc(s->ib, 16u * s->ng); s->rest = (float*)realloc(s->rest, 32u * s->ng);
    if (!s->ia || !s->ib || !s->rest) abort();
    free(last); free(fill);
    return s;
}
static const WvShape* wv_shape(const uint8_t* key, uint32_t n)
{
    const uint64_t h = wv_hash(key, n);
    int ns = __atomic_load_n(&g_wv_ns, __ATOMIC_ACQUIRE);
    for (int i = 0; i < ns; i++) if (g_wv_shape[i]->hash == h && g_wv_shape[i]->n == n && memcmp(g_wv_shape[i]->key, key, 8u * n) == 0) return g_wv_shape[i];
    if (ns >= WV_SHAPES) return NULL;
    while (__atomic_exchange_n(&g_wv_lock, 1, __ATOMIC_ACQUIRE)) _mm_pause();
    const WvShape* r = NULL; int fresh = 0;
    for (int i = ns; i < g_wv_ns && !r; i++) if (g_wv_shape[i]->hash == h && g_wv_shape[i]->n == n && memcmp(g_wv_shape[i]->key, key, 8u * n) == 0) r = g_wv_shape[i];
    if (!r && g_wv_ns < WV_SHAPES) {
        WvShape* s = wv_build(key, n);
        if (s) { s->hash = h; g_wv_shape[g_wv_ns] = s; __atomic_store_n(&g_wv_ns, g_wv_ns + 1, __ATOMIC_RELEASE); r = s; fresh = g_wv_ns; }
    }
    __atomic_store_n(&g_wv_lock, 0, __ATOMIC_RELEASE);
    if (fresh && (fresh <= 12 || !(fresh & 31)))
        fprintf(stderr, "[flags-wave] cloth shape %d: %u constraints, %u points, %u groups (%.1f a group)%s\n",
                fresh, n, r->maxpt + 1, r->ng, (double)n / r->ng, r->bad ? " NOT USED" : "");
    return r;
}

WV_I __m256 wv_neg(__m256 a) { return _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(a), _mm256_set1_epi32((int)0x80000000u))); }
WV_I __m256 wv_fma(__m256 a, __m256 b, __m256 c) { const __m256 p = _mm256_mul_ps(a, b); return _mm256_add_ps(p, c); }   /* two roundings */
WV_I __m256 wv_fnms(__m256 a, __m256 b, __m256 c) { return wv_fma(wv_neg(a), b, c); }
WV_I __m256i wv_row(const uint32_t* t, __m256i i) { return _mm256_permutevar8x32_epi32(_mm256_loadu_si256((const __m256i*)t), i); }
WV_I __m256i wv_sel(__m256i a, __m256i b, __m256i top) { return _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), _mm256_castsi256_ps(top))); }
WV_I __m256i wv_lut32(const uint32_t* t, __m256i i)
{
    const __m256i b3 = _mm256_slli_epi32(i, 28), b4 = _mm256_slli_epi32(i, 27);
    return wv_sel(wv_sel(wv_row(t, i), wv_row(t + 8, i), b3), wv_sel(wv_row(t + 16, i), wv_row(t + 24, i), b3), b4);
}
/* spu_frest, spu_frsqest, spu_fi (with hs_anim_ffix.h's finite estimate, which this file is built with) of spu_helpers.h */
WV_I __m256 wv_frest(__m256 a)
{
    const __m256i x = _mm256_castps_si256(a), ff = _mm256_set1_epi32(0xFF);
    const __m256i e = _mm256_and_si256(_mm256_srli_epi32(x, 23), ff), i = _mm256_and_si256(_mm256_srli_epi32(x, 18), _mm256_set1_epi32(0x1F));
    const __m256i f = _mm256_and_si256(wv_lut32(spu_frest_fraction_lut, i), _mm256_set1_epi32(0x7FFFFF));
    __m256i r = _mm256_andnot_si256(_mm256_cmpgt_epi32(e, _mm256_set1_epi32(252)), _mm256_sub_epi32(_mm256_set1_epi32(253), e));
    r = _mm256_blendv_epi8(r, ff, _mm256_cmpeq_epi32(e, _mm256_setzero_si256()));
    return _mm256_castsi256_ps(_mm256_or_si256(_mm256_or_si256(_mm256_and_si256(x, _mm256_set1_epi32((int)0x80000000u)), _mm256_slli_epi32(r, 23)), f));
}
WV_I __m256 wv_frsqest(__m256 a)
{
    const __m256i x = _mm256_castps_si256(a), ff = _mm256_set1_epi32(0xFF);
    const __m256i e = _mm256_and_si256(_mm256_srli_epi32(x, 23), ff), i = _mm256_and_si256(_mm256_srli_epi32(x, 18), _mm256_set1_epi32(0x3F));
    const __m256i f = _mm256_and_si256(wv_sel(wv_lut32(spu_frsqest_fraction_lut, i), wv_lut32(spu_frsqest_fraction_lut + 32, i), _mm256_slli_epi32(i, 26)), _mm256_set1_epi32(0x7FFFFF));
    __m256i r = _mm256_sub_epi32(_mm256_set1_epi32(190), _mm256_srli_epi32(_mm256_add_epi32(e, _mm256_set1_epi32(1)), 1));
    r = _mm256_blendv_epi8(r, ff, _mm256_cmpeq_epi32(e, _mm256_setzero_si256()));
    return _mm256_castsi256_ps(_mm256_or_si256(_mm256_slli_epi32(r, 23), f));
}
WV_I __m256 wv_fi(__m256 a, __m256 b)
{
    const __m256i est = _mm256_castps_si256(b), y = _mm256_and_si256(_mm256_castps_si256(a), _mm256_set1_epi32(0x7FFFF)), sg = _mm256_set1_epi32((int)0x80000000u);
    const __m256i e = _mm256_and_si256(_mm256_srli_epi32(est, 23), _mm256_set1_epi32(0xFF));
    const __m256i b19 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(est, 10), _mm256_set1_epi32(0x1FFF)), 19);
    const __m256i sy = _mm256_mullo_epi32(_mm256_and_si256(est, _mm256_set1_epi32(0x3FF)), y);
    const __m256i big = _mm256_cmpeq_epi32(_mm256_max_epu32(b19, sy), b19), d = _mm256_sub_epi32(b19, sy);
    const __m256i frac = _mm256_and_si256(_mm256_blendv_epi8(_mm256_srli_epi32(d, 8), _mm256_srli_epi32(d, 9), big), _mm256_set1_epi32(0x7FFFFF));
    const __m256i e2 = _mm256_sub_epi32(e, _mm256_andnot_si256(big, _mm256_set1_epi32(1))), z = _mm256_setzero_si256();
    __m256i r = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(est, sg), _mm256_slli_epi32(e2, 23)), frac);
    r = _mm256_andnot_si256(_mm256_or_si256(_mm256_cmpeq_epi32(e, z), _mm256_cmpeq_epi32(e2, z)), r);
    const __m256i lim = _mm256_set1_epi32(0x7E000000);
    r = _mm256_blendv_epi8(r, _mm256_or_si256(_mm256_and_si256(r, sg), lim), _mm256_cmpgt_epi32(_mm256_andnot_si256(sg, r), lim));
    return _mm256_castsi256_ps(r);
}
WV_I __m256i wv_key(__m256 a)                                       /* the order of spu_fcgt */
{
    const __m256i x = _mm256_castps_si256(a), m = _mm256_and_si256(x, _mm256_set1_epi32(0x7FFFFFFF));
    const __m256i dn = _mm256_cmpeq_epi32(_mm256_and_si256(x, _mm256_set1_epi32(0x7F800000)), _mm256_setzero_si256());
    const __m256i mg = _mm256_andnot_si256(dn, m), ng = _mm256_srai_epi32(x, 31);
    return _mm256_sub_epi32(_mm256_xor_si256(mg, ng), ng);
}
WV_I __m256 wv_gt(__m256 a, __m256 b) { return _mm256_castsi256_ps(_mm256_cmpgt_epi32(wv_key(a), wv_key(b))); }

typedef struct { const WvShape* s; float* p; const float* w; __m256 max, scale, wa, sum, inv; int same; } WvFlag;

WV_I __m256 wv_two(const float* p, uint32_t lo, uint32_t hi) { return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p + 4 * lo)), _mm_load_ps(p + 4 * hi), 1); }
WV_I void wv_load(const float* p, const uint16_t* i, __m256* r)      /* eight points -> x, y, z, w */
{
    const __m256 a = wv_two(p, i[0], i[4]), b = wv_two(p, i[1], i[5]), c = wv_two(p, i[2], i[6]), d = wv_two(p, i[3], i[7]);
    const __m256 t0 = _mm256_unpacklo_ps(a, b), t1 = _mm256_unpackhi_ps(a, b), t2 = _mm256_unpacklo_ps(c, d), t3 = _mm256_unpackhi_ps(c, d);
    r[0] = _mm256_shuffle_ps(t0, t2, 0x44); r[1] = _mm256_shuffle_ps(t0, t2, 0xEE);
    r[2] = _mm256_shuffle_ps(t1, t3, 0x44); r[3] = _mm256_shuffle_ps(t1, t3, 0xEE);
}
WV_I void wv_store(float* p, const uint16_t* i, const __m256* r)
{
    const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]), t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
    const __m256 a = _mm256_shuffle_ps(t0, t2, 0x44), b = _mm256_shuffle_ps(t0, t2, 0xEE), c = _mm256_shuffle_ps(t1, t3, 0x44), d = _mm256_shuffle_ps(t1, t3, 0xEE);
    _mm_store_ps(p + 4 * i[0], _mm256_castps256_ps128(a)); _mm_store_ps(p + 4 * i[1], _mm256_castps256_ps128(b));
    _mm_store_ps(p + 4 * i[2], _mm256_castps256_ps128(c)); _mm_store_ps(p + 4 * i[3], _mm256_castps256_ps128(d));
    _mm_store_ps(p + 4 * i[4], _mm256_extractf128_ps(a, 1)); _mm_store_ps(p + 4 * i[5], _mm256_extractf128_ps(b, 1));
    _mm_store_ps(p + 4 * i[6], _mm256_extractf128_ps(c, 1)); _mm_store_ps(p + 4 * i[7], _mm256_extractf128_ps(d, 1));
}
/* One group: hs_flags_4138_hand's statements, a lane a constraint. */
WV_I void wv_group(WvFlag* f, uint32_t g)
{
    const uint16_t* ia = f->s->ia + 8 * g; const uint16_t* ib = f->s->ib + 8 * g;
    const __m256 one1 = _mm256_castsi256_ps(_mm256_set1_epi32(0x3F800001)), half = _mm256_set1_ps(0.5f), zero = _mm256_setzero_ps();
    __m256 pa[4], pb[4], d[4], q[4], wa, wb, sum, inv;
    wv_load(f->p, ia, pa); wv_load(f->p, ib, pb);
    for (int c = 0; c < 4; c++) { d[c] = _mm256_add_ps(pb[c], wv_neg(pa[c])); q[c] = _mm256_mul_ps(d[c], d[c]); }
    const __m256 xy = wv_fma(d[1], d[1], q[0]), zw = wv_fma(d[3], d[3], q[2]);
    const __m256 L = _mm256_add_ps(zw, xy);
    if (__builtin_expect(f->same, 1)) { wa = wb = f->wa; sum = f->sum; inv = f->inv; }
    else {
        const float* w = f->w;
        wa = _mm256_setr_ps(w[ia[0]], w[ia[1]], w[ia[2]], w[ia[3]], w[ia[4]], w[ia[5]], w[ia[6]], w[ia[7]]);
        wb = _mm256_setr_ps(w[ib[0]], w[ib[1]], w[ib[2]], w[ib[3]], w[ib[4]], w[ib[5]], w[ib[6]], w[ib[7]]);
        sum = _mm256_add_ps(wa, wb); inv = wv_fi(sum, wv_frest(sum));
    }
    __m256 r3 = wv_fi(L, wv_frsqest(L));
    __m256 r2 = _mm256_mul_ps(r3, L);
    __m256 r4 = _mm256_mul_ps(r2, half);
    r3 = wv_fnms(r3, r2, one1);
    r3 = wv_fma(r3, r4, r2);                                        /* len */
    __m256 r8 = wv_fnms(_mm256_loadu_ps(f->s->rest + 8 * g), f->scale, r3);   /* err */
    r2 = wv_frest(r3);
    __m256 r5 = _mm256_mul_ps(wa, r8), r6 = _mm256_mul_ps(wb, r8);
    r2 = wv_fi(r3, r2);
    __m256 r30 = _mm256_mul_ps(r5, inv);
    r8 = _mm256_blendv_ps(r8, wv_neg(r8), wv_gt(zero, r8));
    r3 = wv_fnms(r3, r2, one1);
    f->max = _mm256_blendv_ps(f->max, r8, wv_gt(r8, f->max));
    r5 = wv_fnms(r30, sum, r5);
    r3 = wv_fma(r3, r2, r2);                                        /* 1/len */
    r5 = wv_fma(r5, inv, r30);                                      /* A's share */
    r30 = _mm256_mul_ps(r6, inv);
    r6 = wv_fnms(r30, sum, r6);
    r6 = wv_fma(r6, inv, r30);                                      /* B's share */
    for (int c = 0; c < 4; c++) {
        const __m256 t = _mm256_mul_ps(d[c], r3);
        pa[c] = wv_fma(t, r5, pa[c]);
        pb[c] = wv_fnms(t, r6, pb[c]);
    }
    wv_store(f->p, ia, pa); wv_store(f->p, ib, pb);
}

static float* wv_buf(void)                                          /* per thread: 4 x (points, weights), 64-byte aligned */
{
    static FX_TLS float* t_b;
    if (!t_b) {
        uint8_t* m = (uint8_t*)malloc(4u * (WV_PTS * 20u + 256u) + 64u);
        if (!m) return NULL;
        t_b = (float*)(((uintptr_t)m + 63u) & ~(uintptr_t)63u);
    }
    return t_b;
}
WV_I int wv_apart(uint32_t a, uint32_t an, uint32_t b, uint32_t bn) { return a + an <= b || b + bn <= a; }

/* The flag's shape if its cloth is wide enough to come here together with others, else NULL. */
static const WvShape* wv_wide(const spu_context* c)
{
    const uint32_t S = c->gpr[3]._u32[0];
    if ((S & 15u) || S >= 0x3FE00u) return 0;
    const uint32_t CN = rdw(c->ls, S + 260u) + S + 260u, n = count_of(c->ls, S);
    if (!n || (CN & 7u) || CN >= 0x40000u || CN + 8u * n > 0x40000u) return 0;
    const WvShape* s = wv_shape(c->ls + CN, n);
    return s && !s->bad && 5u * s->ng <= 2u * n ? s : NULL;
}

/* 0x4138 for cx[0..n-1], n = 1..4. sh: their shapes if already looked up.
 * Returns 0, with nothing changed, if one of them does not qualify. */
static int hs_flags_4138_wave(spu_context** cx, int n, const WvShape* const* sh)
{
    WvFlag fl[4];
    uint32_t most = 0;
    float* buf = wv_buf();
    if (!buf) return 0;
    const __m256i sw = _mm256_setr_epi8(3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12, 3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12);
    for (int f = 0; f < n; f++) {
        const uint8_t* ls = cx[f]->ls; WvFlag* x = &fl[f];
        const uint32_t S = cx[f]->gpr[3]._u32[0], P = cx[f]->gpr[4]._u32[0];
        if ((S & 15u) || (P & 15u) || S >= 0x3FE00u || P >= 0x40000u) goto no;
        const uint32_t W = rdw(ls, S + 252u) + S + 252u, CN = rdw(ls, S + 260u) + S + 260u, cnt = count_of(ls, S);
        x->max = _mm256_setzero_ps(); x->s = NULL;
        if (!cnt) continue;
        if ((W & 3u) || (CN & 3u) || W >= 0x40000u || CN >= 0x40000u || CN + 8u * cnt > 0x40000u) goto no;
        if (CN & 4u) goto no;                                       /* a constraint must lie inside one quadword */
        const WvShape* s = sh ? sh[f] : wv_shape(ls + CN, cnt);
        if (!s || s->bad) goto no;
        const uint32_t np = s->maxpt + 1;
        if (P + 16u * np > 0x40000u || W + 4u * np > 0x40000u) goto no;
        if (!wv_apart(P, 16u * np, S, 0x130u) || !wv_apart(P, 16u * np, W, 4u * np) || !wv_apart(P, 16u * np, CN, 8u * cnt)) goto no;
        x->s = s;
        x->p = buf + f * (WV_PTS * 5u + 64u); float* w = x->p + WV_PTS * 4u; x->w = w;
        int same = 1; uint32_t w0; memcpy(&w0, ls + W, 4);
        for (uint32_t k = 0; k < np; k++) { uint32_t v; memcpy(&v, ls + W + 4u * k, 4); same &= v == w0; v = __builtin_bswap32(v); memcpy(&w[k], &v, 4); }
        x->same = same;
        x->wa = _mm256_set1_ps(w[0]); x->sum = _mm256_add_ps(x->wa, x->wa); x->inv = wv_fi(x->sum, wv_frest(x->sum));
        x->scale = _mm256_castsi256_ps(_mm256_set1_epi32((int)rdw_rot(ls, S + 24u, 24u)));
        uint32_t k = 0;
        for (; k + 2 <= np; k += 2) _mm256_store_si256((__m256i*)(x->p + 4 * k), _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(ls + P + 16u * k)), sw));
        if (k < np) _mm_store_si128((__m128i*)(x->p + 4 * k), _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(ls + P + 16u * k)), _mm256_castsi256_si128(sw)));
        if (s->ng > most) most = s->ng;
    }
    for (uint32_t g = 0; g < most; g++)                             /* in turns: a flag's next group needs its last one's results */
        for (int f = 0; f < n; f++) if (fl[f].s && g < fl[f].s->ng) wv_group(&fl[f], g);
    for (int f = 0; f < n; f++) {
        const WvFlag* x = &fl[f]; uint8_t* ls = cx[f]->ls;
        const uint32_t S = cx[f]->gpr[3]._u32[0], P = cx[f]->gpr[4]._u32[0], np = x->s ? x->s->maxpt + 1 : 0;
        uint32_t k = 0;
        for (; k + 2 <= np; k += 2) _mm256_storeu_si256((__m256i*)(ls + P + 16u * k), _mm256_shuffle_epi8(_mm256_load_si256((const __m256i*)(x->p + 4 * k)), sw));
        if (k < np) _mm_storeu_si128((__m128i*)(ls + P + 16u * k), _mm_shuffle_epi8(_mm_load_si128((const __m128i*)(x->p + 4 * k)), _mm256_castsi256_si128(sw)));
        fx_pins(ls, S, P);
        /* every lane is 0 or a positive number: the largest is the largest integer */
        const __m256i m = _mm256_castps_si256(x->max);
        __m128i h = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
        h = _mm_max_epi32(h, _mm_shuffle_epi32(h, 0x4E)); h = _mm_max_epi32(h, _mm_shuffle_epi32(h, 0xB1));
        cx[f]->gpr[3] = splat((uint32_t)_mm_cvtsi128_si32(h));
    }
    __atomic_fetch_add(&g_wv_flags, (unsigned long long)n, __ATOMIC_RELAXED);
    return 1;
no:
    if (__atomic_fetch_add(&g_wv_back, 1, __ATOMIC_RELAXED) < 4) fprintf(stderr, "[flags-wave] a flag did not qualify: hand solver\n");
    return 0;
}

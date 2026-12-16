/* HS_ARMY2_FAST: three exact cuts in army2's per-neighbour pass (chunk 0x7A58), 2026-12-13.
 *
 * From the instruction-level read of flight 184's profile (log 225, docs/perf_ch5_options_2026-12-13.md
 * section 7): the pass is 67% of the army2 job and has no memory waits; its time is in three places
 * that have a cheaper form giving the same bits.
 *
 *   bit 1  the divide loop round by round in vector form        (hs_spu_udiv_rounds, hs_spu_udiv.h)
 *   bit 2  the pass's integer-to-float conversions (cuflt, scale 155 = no scale) as one plain
 *          conversion when every word of the input is below 2^24
 *   bit 4  the reciprocal estimate of the constant 25.0 (frest, then fi) kept instead of worked out
 *          again for every neighbour
 *   bit 8  check mode: the lift's own statement runs as well and the two results are compared
 *
 * hs_army2_fast holds the bits in force (hs_jobnt_army2.c: HS_ARMY2_FAST = 0, 1 or 2, HS_ARMY2_FAST_AB
 * on/off turns, HS_ARMY2_FAST_CUTS = which of the three, default all).
 *
 * WHY EACH IS EXACT, for every input and not only the game's:
 *   - Conversion. spu_cuflt(a, 155) of a word v is v as a float, cut off toward zero when v needs more
 *     than 24 bits (spu_cuflt_ref: spu__sf_pack(0, v, 0); 0 gives +0). Below 2^24 nothing is cut off:
 *     the value is exact, so the host's own conversion gives the same bits whatever its rounding mode,
 *     and 0 gives +0 as well. The test "no word has a bit in 0xFF000000" is made on every use; a word
 *     at or above 2^24 takes the lift's statement as before. In the game the test never fails (see the
 *     ledger row for the proof by the code and the counts of check mode).
 *   - Reciprocal. frest and fi are pure functions of their inputs' bits (table lookups and integer
 *     work, spu_helpers.h). The kept results are what the build's own spu_frest and spu_fi give for
 *     25.0 in all four words, worked out once at start-up. They are used only when the inputs are
 *     bit for bit that constant (fi: and its second input is the kept estimate); anything else takes
 *     the lift's statement.
 *   - Divide. See hs_spu_udiv.h: the same seven statements every round.
 *
 * Forced into the army2 module's hooked copy by scripts/spu_lift_memo.py --fast, which rewrites only
 * the statements of the pass itself and stops with an error if it does not find exactly what it expects. */
#ifndef HS_ARMY2_FAST_H
#define HS_ARMY2_FAST_H
#include <stdint.h>
#if defined(__SSE4_1__) || defined(__AVX2__)
#include <immintrin.h>
#define HS_A2F_VECTOR 1
#else
#define HS_A2F_VECTOR 0
#endif
#define HS_A2F_DIV   1
#define HS_A2F_CONV  2
#define HS_A2F_RECIP 4
#define HS_A2F_CHECK 8
#define HS_A2F_C25   0x41C80000u            /* 25.0f */
#ifdef __cplusplus
extern "C" {
#endif
extern int hs_army2_fast;                   /* the bits in force; 0 = the lift as it is */
extern u128 hs_army2_fast_k[2];             /* [0] = spu_frest(25.0 x4), [1] = spu_fi(25.0 x4, [0]) */
/* which: 0 divide, 1 conversion, 2 frest, 3 fi */
extern void hs_army2_fast_bad(int which);
/* check mode only. taken: 1 = the short form was used, 0 = the input was outside it */
extern void hs_army2_fast_count(int which, int taken);
#ifdef __cplusplus
}
#endif

#define HS_A2F_INLINE static inline __attribute__((always_inline))

HS_A2F_INLINE int hs_a2f_same(u128 a, u128 b) { return a._u64[0] == b._u64[0] && a._u64[1] == b._u64[1]; }

/* 1 when every word is below 2^24 */
HS_A2F_INLINE int hs_a2f_small(u128 a)
{
#if HS_A2F_VECTOR
    return _mm_testz_si128(_mm_loadu_si128((const __m128i*)a._u32), _mm_set1_epi32((int)0xFF000000u));
#else
    return ((a._u32[0] | a._u32[1] | a._u32[2] | a._u32[3]) & 0xFF000000u) == 0;
#endif
}
/* the plain conversion; only for inputs hs_a2f_small() accepts */
HS_A2F_INLINE u128 hs_a2f_conv(u128 a)
{
    u128 r;
#if HS_A2F_VECTOR
    _mm_storeu_si128((__m128i*)r._u32, _mm_castps_si128(_mm_cvtepi32_ps(_mm_loadu_si128((const __m128i*)a._u32))));
#else
    for (int i = 0; i < 4; i++) { const float f = (float)(int32_t)a._u32[i]; memcpy(&r._u32[i], &f, 4); }
#endif
    return r;
}
/* 1 when all four words are 25.0f */
HS_A2F_INLINE int hs_a2f_is25(u128 a)
{
#if HS_A2F_VECTOR
    return _mm_movemask_epi8(_mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)a._u32), _mm_set1_epi32((int)HS_A2F_C25))) == 0xFFFF;
#else
    return a._u32[0] == HS_A2F_C25 && a._u32[1] == HS_A2F_C25 && a._u32[2] == HS_A2F_C25 && a._u32[3] == HS_A2F_C25;
#endif
}

/* r = spu_cuflt(a, 155) */
HS_A2F_INLINE u128 hs_a2_cuflt155(u128 a)
{
    const int f = hs_army2_fast;
    if (f & HS_A2F_CONV) {
        if (__builtin_expect(hs_a2f_small(a), 1)) {
            const u128 r = hs_a2f_conv(a);
            if (__builtin_expect(f & HS_A2F_CHECK, 0)) {
                if (!hs_a2f_same(r, spu_cuflt(a, 155))) hs_army2_fast_bad(1);
                hs_army2_fast_count(1, 1);
            }
            return r;
        }
        if (f & HS_A2F_CHECK) hs_army2_fast_count(1, 0);
    }
    return spu_cuflt(a, 155);
}
/* r = spu_frest(a) */
HS_A2F_INLINE u128 hs_a2_frest25(u128 a)
{
    const int f = hs_army2_fast;
    if (f & HS_A2F_RECIP) {
        if (__builtin_expect(hs_a2f_is25(a), 1)) {
            const u128 r = hs_army2_fast_k[0];
            if (__builtin_expect(f & HS_A2F_CHECK, 0)) {
                if (!hs_a2f_same(r, spu_frest(a))) hs_army2_fast_bad(2);
                hs_army2_fast_count(2, 1);
            }
            return r;
        }
        if (f & HS_A2F_CHECK) hs_army2_fast_count(2, 0);
    }
    return spu_frest(a);
}
/* r = spu_fi(a, b) */
HS_A2F_INLINE u128 hs_a2_fi25(u128 a, u128 b)
{
    const int f = hs_army2_fast;
    if (f & HS_A2F_RECIP) {
        if (__builtin_expect(hs_a2f_is25(a) && hs_a2f_same(b, hs_army2_fast_k[0]), 1)) {
            const u128 r = hs_army2_fast_k[1];
            if (__builtin_expect(f & HS_A2F_CHECK, 0)) {
                if (!hs_a2f_same(r, spu_fi(a, b))) hs_army2_fast_bad(3);
                hs_army2_fast_count(3, 1);
            }
            return r;
        }
        if (f & HS_A2F_CHECK) hs_army2_fast_count(3, 0);
    }
    return spu_fi(a, b);
}
#endif

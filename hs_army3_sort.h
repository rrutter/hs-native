/* The army3 job's sort, natively (included by hs_jobnt_army3.c).
 *
 * What it replaces (module 4242AE02, PS5 log 168 through run/scratch/ps5lines.py): about 80% of
 * the army3 job is ONE call, 0x42D0 -> 0x8BA8(first, last, last - first): std::sort of the
 * soldier list, 16-byte elements, as the Dinkumware library compiles it: 0x8BA8 = _Sort
 * (quicksort while more than 32 elements and the depth allowance lasts, then insertion sort
 * by rotate, or heap sort when the allowance ran out), 0x57C0 = _Unguarded_partition with its
 * median of three / of nine. The rule it sorts by, inlined 47 times, is
 *
 *     less(a, b):  ta = type(a), tb = type(b)
 *                  ta != tb   ->  ta < tb
 *                  ta <  0xFE ->  idx(a) < idx(b)
 *                  else       ->  dist(a) < dist(b)          (the SPU's float compare, fcgt)
 *     idx(e)  = u16 at e + 12, low 12 bits
 *     rec(e)  = [0xAA40] + 32 * u16 at ([0xAA30] + 2 * idx(e))
 *     type(e) = byte at rec(e) + 26,   dist(e) = float at rec(e) + 0
 *
 * and each of those reads is an unaligned load built from lqx + rotqby: about 100 SPU
 * instructions a comparison, a few hundred host instructions in the lift.
 *
 * Here: one 64-bit key per element (type in the high half; idx, or the float's order key, in
 * the low half), so less(a, b) is key(a) < key(b), and then THE SAME ALGORITHM on the keys,
 * step for step, so that elements the rule calls equal come out in the same order as on the
 * PS3. The elements are moved once at the end.
 *
 * Preconditions (hs_army3_sort_ok; a call that fails one runs the lifted function): the
 * list is word-aligned whole elements inside local store, the tables are aligned, and nothing
 * the rule reads lies inside the list or in the stack the lifted sort would have used.
 *
 * What it leaves different from the lifted function, by design: the scratch registers
 * ($2..$79; nothing after the call at 0x4B34 reads one before writing it, a scan of every
 * path from 0x4B38 to the function's return says so) and the dead stack below the stack
 * pointer. Checked at that interface by HS_ARMY3_NATIVE=4. */
#include <stddef.h>

typedef struct { uint64_t key; uint32_t src; uint32_t pad; } a3_k;

#define A3_LT(a, b) ((a).key < (b).key)
static inline void a3_swap(a3_k* a, a3_k* b) { const a3_k t = *a; *a = *b; *b = t; }

static JN_TLS unsigned t_a3_parts, t_a3_heaps, t_a3_inserts;      /* this call: partitions, heap sorts, insertion sorts */
static int g_a3_break;                  /* HS_ARMY3_SORT_BREAK=1: the control (equal elements swapped in the median) */
static inline void a3_med3(a3_k* f, a3_k* m, a3_k* l)
{
    if (A3_LT(*m, *f) || (__builtin_expect(g_a3_break, 0) && !A3_LT(*f, *m))) a3_swap(m, f);
    if (A3_LT(*l, *m)) a3_swap(l, m);
    if (A3_LT(*m, *f)) a3_swap(m, f);
}
static inline void a3_median(a3_k* f, a3_k* m, a3_k* l)
{
    if (40 < l - f) {                                   /* 0x57DC: il 655 against the byte distance */
        const ptrdiff_t s = (l - f + 1) / 8;
        a3_med3(f, f + s, f + 2 * s);
        a3_med3(m - s, m, m + s);
        a3_med3(l - 2 * s, l - s, l);
        a3_med3(f + s, m, l - s);
    } else
        a3_med3(f, m, l);
}
/* 0x57C0 */
static void a3_partition(a3_k* first, a3_k* last, a3_k** out_first, a3_k** out_last)
{
    a3_k* const mid = first + (last - first) / 2;
    t_a3_parts++;
    a3_median(first, mid, last - 1);
    a3_k* pfirst = mid;
    a3_k* plast = pfirst + 1;
    while (first < pfirst && !A3_LT(*(pfirst - 1), *pfirst) && !A3_LT(*pfirst, *(pfirst - 1))) --pfirst;
    while (plast < last && !A3_LT(*plast, *pfirst) && !A3_LT(*pfirst, *plast)) ++plast;
    a3_k* gfirst = plast;
    a3_k* glast = pfirst;
    for (;;) {
        for (; gfirst < last; ++gfirst)
            if (A3_LT(*pfirst, *gfirst)) ;
            else if (A3_LT(*gfirst, *pfirst)) break;
            else a3_swap(plast++, gfirst);
        for (; first < glast; --glast)
            if (A3_LT(*(glast - 1), *pfirst)) ;
            else if (A3_LT(*pfirst, *(glast - 1))) break;
            else a3_swap(--pfirst, glast - 1);
        if (glast == first && gfirst == last) { *out_first = pfirst; *out_last = plast; return; }
        if (glast == first) {                           /* no room at the bottom: the pivot run moves up */
            if (plast != gfirst) a3_swap(pfirst, plast);
            ++plast;
            a3_swap(pfirst++, gfirst++);
        } else if (gfirst == last) {                    /* no room at the top: the pivot run moves down */
            if (--glast != --pfirst) a3_swap(glast, pfirst);
            a3_swap(pfirst, --plast);
        } else
            a3_swap(gfirst++, --glast);
    }
}
/* _Insertion_sort: each element is rotated to its place (the library's rotate, 0x9064.. with its
 * greatest-common-divisor loop, moves one element down past its greater neighbours) */
static void a3_insertion(a3_k* first, a3_k* last)
{
    if (first == last) return;
    for (a3_k* next = first; ++next != last; ) {
        a3_k* dest;
        if (A3_LT(*next, *first)) dest = first;
        else {
            dest = next;
            for (a3_k* d0 = dest; A3_LT(*next, *--d0); ) dest = d0;
        }
        if (dest != next) {
            const a3_k v = *next;
            memmove(dest + 1, dest, (size_t)((char*)next - (char*)dest));
            *dest = v;
        }
    }
}
static inline void a3_push_heap(a3_k* first, ptrdiff_t hole, ptrdiff_t top, a3_k val)
{
    for (ptrdiff_t idx = (hole - 1) / 2; top < hole && A3_LT(first[idx], val); idx = (hole - 1) / 2) {
        first[hole] = first[idx];
        hole = idx;
    }
    first[hole] = val;
}
static inline void a3_adjust_heap(a3_k* first, ptrdiff_t hole, ptrdiff_t bottom, a3_k val)
{
    const ptrdiff_t top = hole;
    ptrdiff_t idx = 2 * hole + 2;
    for (; idx < bottom; idx = 2 * idx + 2) {
        if (A3_LT(first[idx], first[idx - 1])) --idx;
        first[hole] = first[idx], hole = idx;
    }
    if (idx == bottom) {
        first[hole] = first[bottom - 1];
        hole = bottom - 1;
    }
    a3_push_heap(first, hole, top, val);
}
static void a3_heap_sort(a3_k* first, a3_k* last)
{
    const ptrdiff_t bottom = last - first;
    if (1 < bottom)
        for (ptrdiff_t hole = bottom / 2; 0 < hole; ) { --hole; a3_adjust_heap(first, hole, bottom, first[hole]); }
    for (; 1 < last - first; --last) {
        const a3_k val = *(last - 1);
        *(last - 1) = *first;
        a3_adjust_heap(first, 0, (last - 1) - first, val);
    }
}
/* 0x8BA8 */
static void a3_sort(a3_k* first, a3_k* last, int32_t ideal)
{
    ptrdiff_t count;
    for (; 32 < (count = last - first) && 0 < ideal; ) {
        a3_k* mf; a3_k* ml;
        a3_partition(first, last, &mf, &ml);
        ideal /= 2, ideal += ideal / 2;
        if (mf - first < last - ml) { a3_sort(first, mf, ideal); first = ml; }
        else                        { a3_sort(ml, last, ideal); last = mf; }
    }
    if (32 < count) { t_a3_heaps++; a3_heap_sort(first, last); }
    else if (1 < count) { t_a3_inserts++; a3_insertion(first, last); }
}

#define A3_LSM 0x3FFFFu
static inline uint32_t a3_be16(const uint8_t* ls, uint32_t a) { a &= A3_LSM; return ((uint32_t)ls[a] << 8) | ls[a + 1]; }
static inline uint32_t a3_be32(const uint8_t* ls, uint32_t a)
{
    a &= A3_LSM;
    return ((uint32_t)ls[a] << 24) | ((uint32_t)ls[a + 1] << 16) | ((uint32_t)ls[a + 2] << 8) | ls[a + 3];
}
/* spu_fcgt's order (spu_helpers.h, spu__sf_key): exponent 0 is zero, the rest by sign and magnitude */
static inline uint32_t a3_fkey(uint32_t x)
{
    if (!(x & 0x7F800000u)) return 0x80000000u;
    const uint32_t m = x & 0x7FFFFFFFu;
    return (x & 0x80000000u) ? 0x80000000u - m : 0x80000000u + m;
}

typedef struct { uint32_t first, n, tab, recs, sp; int32_t ideal; } a3_args;

/* the call's arguments, and the preconditions that need no look at the elements */
static inline int a3_get(const spu_context* ctx, a3_args* a)
{
    const uint8_t* const ls = ctx->ls;
    const uint32_t first = ctx->gpr[3]._u32[0], last = ctx->gpr[4]._u32[0];
    a->first = first;
    a->ideal = (int32_t)ctx->gpr[5]._u32[0];
    a->sp = ctx->gpr[1]._u32[0];
    a->tab = a3_be32(ls, 0xAA30);
    a->recs = a3_be32(ls, 0xAA40);
    if (last < first || last > 0x40000u || (first & 3) || ((last - first) & 15)) return 0;
    a->n = (last - first) >> 4;
    if ((a->tab & 1) || (a->recs & 3)) return 0;
    if (a->sp > 0x3FFE0u || (a->sp & 15) || a->sp < HS_JOBNT_STACK) return 0;
    if (last > a->sp - HS_JOBNT_STACK && first < a->sp + 0x20u) return 0;      /* the list in the sort's own stack */
    return 1;
}
/* is [a, a + len) clear of the list and of the stack the lifted sort writes? (a is masked, len <= 4) */
static inline int a3_clear(const a3_args* g, uint32_t a, uint32_t len)
{
    const uint32_t lo = g->first, hi = g->first + 16 * g->n, slo = g->sp - HS_JOBNT_STACK, shi = g->sp + 0x20u;
    if (a + len > 0x40000u) return 0;
    return (a + len <= lo || a >= hi) && (a + len <= slo || a >= shi);
}
static inline int a3_key(const uint8_t* ls, const a3_args* g, uint32_t i, uint64_t* key)
{
    const uint32_t e = g->first + 16 * i;
    const uint32_t idx = a3_be16(ls, e + 12) & 0xFFFu;
    const uint32_t m = (g->tab + 2 * idx) & A3_LSM;
    const uint32_t r = (g->recs + (a3_be16(ls, m) << 5)) & A3_LSM, tb = (r + 26) & A3_LSM;
    if (!a3_clear(g, m, 2) || !a3_clear(g, r, 4) || !a3_clear(g, tb, 1)) return 0;
    const uint32_t type = ls[tb];
    *key = ((uint64_t)type << 32) | (type < 0xFEu ? idx : a3_fkey(a3_be32(ls, r)));
    return 1;
}

static JN_TLS a3_k* t_a3_keys;
static JN_TLS uint8_t* t_a3_copy;
static JN_TLS int t_a3_ready;          /* hs_army3_sort_ok built the keys of this call */
static unsigned long long g_a3_calls, g_a3_elems, g_a3_most, g_a3_parts, g_a3_heaps, g_a3_inserts;

/* 1 = the native sort can take this call (and its keys are built) */
static int hs_army3_sort_ok(spu_context* ctx)
{
    a3_args g;
    t_a3_ready = 0;
    if (!a3_get(ctx, &g)) return 0;
    if (!t_a3_keys) {
        const char* b = getenv("HS_ARMY3_SORT_BREAK");
        if (b && *b == '1') { g_a3_break = 1; fprintf(stderr, "[" JN_TAG "] HS_ARMY3_SORT_BREAK=1: the native sort is WRONG on purpose (tie order)\n"); }
        t_a3_keys = (a3_k*)malloc(sizeof(a3_k) * (SPU_LS_SIZE / 16));
        t_a3_copy = (uint8_t*)malloc(SPU_LS_SIZE);
        if (!t_a3_keys || !t_a3_copy) abort();
    }
    a3_k* const k = t_a3_keys;
    const uint8_t* const ls = ctx->ls;
    for (uint32_t i = 0; i < g.n; i++) {
        if (!a3_key(ls, &g, i, &k[i].key)) return 0;
        k[i].src = i; k[i].pad = 0;
    }
    t_a3_ready = 1;
    return 1;
}
/* the sort itself; call only after hs_army3_sort_ok said 1 for this state. 0 = done (as a tree's root) */
static int hs_army3_sort(spu_context* ctx)
{
    a3_args g;
    if (!t_a3_ready && !hs_army3_sort_ok(ctx)) {
        fprintf(stderr, "[" JN_TAG "] FATAL: the native sort was run on a call it cannot take\n");
        abort();
    }
    t_a3_ready = 0;
    a3_get(ctx, &g);
    a3_k* const k = t_a3_keys;
    t_a3_parts = t_a3_heaps = t_a3_inserts = 0;
    a3_sort(k, k + g.n, g.ideal);
    __atomic_fetch_add(&g_a3_parts, t_a3_parts, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_a3_heaps, t_a3_heaps, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_a3_inserts, t_a3_inserts, __ATOMIC_RELAXED);
    uint8_t* const e = ctx->ls + g.first;
    memcpy(t_a3_copy, e, (size_t)g.n * 16);
    for (uint32_t i = 0; i < g.n; i++) memcpy(e + 16 * (size_t)i, t_a3_copy + 16 * (size_t)k[i].src, 16);
    spu_ls_write128(ctx, g.sp + 0x10u, ctx->gpr[0]);     /* 0x8BC4: the link register into the caller's frame */
    __atomic_fetch_add(&g_a3_calls, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_a3_elems, g.n, __ATOMIC_RELAXED);
    if (g.n > __atomic_load_n(&g_a3_most, __ATOMIC_RELAXED)) __atomic_store_n(&g_a3_most, g.n, __ATOMIC_RELAXED);
    return 0;
}

/* ---- stress test (HS_ARMY3_NATIVE=4 + HS_ARMY3_SORT_STRESS=<rounds a call>): before a real call is
 * checked, the same local store with the list shuffled, cut short, the soldiers' types and distances
 * redrawn from a few values (many ties, both zeros, tiny and huge numbers, not-a-number) and the depth
 * allowance made small (the heap sort) -- each such list sorted natively and by the lifted function
 * and compared like a real call. hs_jobnt.c puts local store and registers back afterwards. */
static inline uint32_t a3_rnd(uint64_t* s)
{
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
    return (uint32_t)(*s >> 16);
}
static void hs_army3_sort_stress_prep(spu_context* ctx, unsigned long long seed)
{
    a3_args g;
    if (!a3_get(ctx, &g) || g.n < 2) return;
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
    uint8_t* const ls = ctx->ls;
    uint8_t* const e = ls + g.first;
    uint32_t n = g.n;
    static const uint32_t sizes[] = { 2, 3, 5, 16, 31, 32, 33, 34, 40, 41, 42, 43, 48, 49, 64, 65, 100, 129, 200, 257, 400 };
    const uint32_t how = a3_rnd(&s) % 4;
    if (how == 0) { const uint32_t c = sizes[a3_rnd(&s) % (sizeof sizes / sizeof sizes[0])]; if (c < n) n = c; }
    else if (how == 1) n = 2 + a3_rnd(&s) % (n - 1);
    /* the records first (the list's order does not matter yet): types and distances from small sets */
    static const uint32_t fl[] = { 0x00000000u, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x3F800000u, 0xBF800000u, 0x3F800001u,
                                   0x40490FDBu, 0xC0490FDBu, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00001u, 0x7FFFFFFFu,
                                   0x00800000u, 0x80800000u, 0x41200000u, 0x41200000u, 0x42C80000u, 0x447A0000u };
    static const uint8_t ty[] = { 0x00, 0x01, 0x02, 0x7F, 0x80, 0xFD, 0xFE, 0xFF, 0xFE, 0xFF, 0xFF };
    const uint32_t rec_how = a3_rnd(&s) % 5;      /* 0: as the game left them */
    const uint32_t nfl = 1 + a3_rnd(&s) % (sizeof fl / sizeof fl[0]), nty = 1 + a3_rnd(&s) % (sizeof ty / sizeof ty[0]);
    const uint32_t ty0 = a3_rnd(&s);
    if (rec_how)
        for (uint32_t i = 0; i < g.n; i++) {
            const uint32_t idx = a3_be16(ls, g.first + 16 * i + 12) & 0xFFFu;
            const uint32_t m = (g.tab + 2 * idx) & A3_LSM;
            const uint32_t r = (g.recs + (a3_be16(ls, m) << 5)) & A3_LSM, tb = (r + 26) & A3_LSM;
            if (!a3_clear(&g, m, 2) || !a3_clear(&g, r, 4) || !a3_clear(&g, tb, 1)) continue;
            if (rec_how != 1) ls[tb] = rec_how == 4 ? (uint8_t)(0xFE + (a3_rnd(&s) & 1)) : ty[(ty0 + a3_rnd(&s) % nty) % (sizeof ty / sizeof ty[0])];
            if (rec_how != 2) {
                const uint32_t f = (a3_rnd(&s) & 7) ? fl[a3_rnd(&s) % nfl] : a3_rnd(&s) ^ (a3_rnd(&s) << 16);
                ls[r] = (uint8_t)(f >> 24); ls[r + 1] = (uint8_t)(f >> 16); ls[r + 2] = (uint8_t)(f >> 8); ls[r + 3] = (uint8_t)f;
            }
        }
    /* the list: shuffled, reversed or as it is */
    const uint32_t ord = a3_rnd(&s) % 6;
    if (ord <= 3)
        for (uint32_t i = g.n - 1; i > 0; i--) {
            const uint32_t j = a3_rnd(&s) % (i + 1);
            uint8_t t[16]; memcpy(t, e + 16 * (size_t)i, 16); memcpy(e + 16 * (size_t)i, e + 16 * (size_t)j, 16); memcpy(e + 16 * (size_t)j, t, 16);
        }
    else if (ord == 4)
        for (uint32_t i = 0, j = g.n - 1; i < j; i++, j--) {
            uint8_t t[16]; memcpy(t, e + 16 * (size_t)i, 16); memcpy(e + 16 * (size_t)i, e + 16 * (size_t)j, 16); memcpy(e + 16 * (size_t)j, t, 16);
        }
    ctx->gpr[4]._u32[0] = g.first + 16 * n;
    static const int32_t ideals[] = { 1, 2, 3, 4, 6, 9, 14, 0, -1 };
    const uint32_t ih = a3_rnd(&s) % 3;
    ctx->gpr[5]._u32[0] = ih == 0 ? n : ih == 1 ? (uint32_t)ideals[a3_rnd(&s) % (sizeof ideals / sizeof ideals[0])] : 1 + a3_rnd(&s) % (2 * n);
}
static void hs_army3_sort_report(void)
{
    const unsigned long long c = __atomic_load_n(&g_a3_calls, __ATOMIC_RELAXED);
    fprintf(stderr, "[" JN_TAG "] native sort: %llu lists, %.1f soldiers a list, longest %llu; steps taken: %llu partitions, %llu insertion sorts, %llu heap sorts\n",
            c, c ? (double)__atomic_load_n(&g_a3_elems, __ATOMIC_RELAXED) / (double)c : 0.0, __atomic_load_n(&g_a3_most, __ATOMIC_RELAXED),
            __atomic_load_n(&g_a3_parts, __ATOMIC_RELAXED), __atomic_load_n(&g_a3_inserts, __ATOMIC_RELAXED), __atomic_load_n(&g_a3_heaps, __ATOMIC_RELAXED));
}

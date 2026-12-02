/*
 * CRAYON TURBO ENGINE v6.1
 * ========================
 * High-throughput SIMD (AVX2 / AVX-512) + Multi-Worker DAT Tokenizer.
 *
 * Architecture:
 *  - 64-byte SIMD block bitmask scanner (AVX2 32B / AVX-512 64B) with tzcnt/ctzll.
 *  - Branchless 1..16-byte word key extraction + SSE4.2 hardware CRC32C hashing.
 *  - Direct-mapped 16KB L1d-resident word cache + 2-way L3-resident L2 word cache.
 *  - Compile-time specialized hot loops (space_prefix=0/1, has_caw=0/1).
 *  - Pre-sized output buffers (tokens <= bytes): zero bounds checks in hot loop.
 *  - Persistent spin+sem_wait worker pool with CPU affinity awareness.
 */

#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>

#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
  #define HAVE_X86 1
  #include <cpuid.h>
  #include <immintrin.h>
  #ifdef __AVX2__
    #define HAVE_AVX2 1
  #else
    #define HAVE_AVX2 0
  #endif
  #if defined(__AVX512F__) && defined(__AVX512BW__)
    #define HAVE_AVX512 1
  #else
    #define HAVE_AVX512 0
  #endif
#else
  #define HAVE_X86 0
  #define HAVE_AVX2 0
  #define HAVE_AVX512 0
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define LIKELY(x)   __builtin_expect(!!(x), 1)
  #define UNLIKELY(x) __builtin_expect(!!(x), 0)
  #define FORCE_INLINE static inline __attribute__((always_inline))
#else
  #define LIKELY(x)   (x)
  #define UNLIKELY(x) (x)
  #define FORCE_INLINE static inline
#endif

/* ── Cache & Pool Constants ─────────────────────────────────── */
#define L1_SETS         512u
#define L1_SET_MASK     (L1_SETS - 1u)          /* 512 * 32B = 16KB direct-mapped (L1d-resident) */
#define L2_SETS_SHIFT   15
#define L2_SETS         (1u << L2_SETS_SHIFT)   /* 32K * 2 * 32B = 2MB per worker */
#define L2_SET_MASK     (L2_SETS - 1u)
#define WC_WAYS         2u
#define L1_TOTAL        L1_SETS
#define L2_TOTAL        (L2_SETS * WC_WAYS)

#define MAX_WORD_LEN    128
#define MAX_WORKERS     64
#define MIN_CHUNK_BYTES (32 * 1024)
#define SPIN_ITERS      80000

typedef struct {
    uint64_t v0;
    uint64_t v1;
    int32_t  ids[3];
    uint8_t  ntoks;
    uint8_t  wlen;
    uint16_t _pad;
} L1Entry; /* 32 bytes: exact <=16-byte word match */

typedef struct {
    uint64_t key;
    int32_t  ids[4];
    int32_t  ntoks;
    int32_t  _pad;
} WCEntry; /* 32 bytes: 2 ways = 64-byte cache line */

typedef struct {
    int32_t *d;
    size_t   n;
    size_t   cap;
} TBuf;

static const uint64_t M16[17][2] = {
    {0x0000000000000000ULL, 0x0000000000000000ULL},
    {0x00000000000000FFULL, 0x0000000000000000ULL},
    {0x000000000000FFFFULL, 0x0000000000000000ULL},
    {0x0000000000FFFFFFULL, 0x0000000000000000ULL},
    {0x00000000FFFFFFFFULL, 0x0000000000000000ULL},
    {0x000000FFFFFFFFFFULL, 0x0000000000000000ULL},
    {0x0000FFFFFFFFFFFFULL, 0x0000000000000000ULL},
    {0x00FFFFFFFFFFFFFFULL, 0x0000000000000000ULL},
    {0xFFFFFFFFFFFFFFFFULL, 0x0000000000000000ULL},
    {0xFFFFFFFFFFFFFFFFULL, 0x00000000000000FFULL},
    {0xFFFFFFFFFFFFFFFFULL, 0x000000000000FFFFULL},
    {0xFFFFFFFFFFFFFFFFULL, 0x0000000000FFFFFFULL},
    {0xFFFFFFFFFFFFFFFFULL, 0x00000000FFFFFFFFULL},
    {0xFFFFFFFFFFFFFFFFULL, 0x000000FFFFFFFFFFULL},
    {0xFFFFFFFFFFFFFFFFULL, 0x0000FFFFFFFFFFFFULL},
    {0xFFFFFFFFFFFFFFFFULL, 0x00FFFFFFFFFFFFFFULL},
    {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL},
};

/* ── Global DAT State ───────────────────────────────────────── */
static const int32_t *g_base   = NULL;
static const int32_t *g_check  = NULL;
static const int32_t *g_values = NULL;
static uint32_t       g_size   = 0;
static int32_t        g_unk_id = 1;

static int32_t g_byte_lut[256];
static int32_t g_fast_sep_lut[256];
static uint8_t g_isword[256];
static uint8_t g_can_extend[256];
static uint8_t g_has_space_prefix = 0;
static uint8_t g_cross_after_word[256];
static uint8_t g_has_caw = 0;

static Py_buffer g_pybuf;
static int       g_pybuf_held = 0;
static PyObject *g_buf_owner  = NULL;

static PyObject **g_intcache    = NULL;
static uint32_t   g_intcache_sz = 0;

static atomic_uint g_wc_gen = 1;

/* ── Output Buffer Helpers ──────────────────────────────────── */
static inline int tb_ensure(TBuf *b, size_t need) {
    if (LIKELY(b->cap >= need)) return 0;
    size_t ncap = b->cap ? b->cap : 4096;
    while (ncap < need) ncap *= 2;
    int32_t *nd = (int32_t *)realloc(b->d, ncap * sizeof(int32_t));
    if (!nd) return -1;
    b->d = nd;
    b->cap = ncap;
    return 0;
}

static inline void tb_free(TBuf *b) {
    free(b->d);
    b->d = NULL;
    b->n = 0;
    b->cap = 0;
}

/* ── Int Cache ──────────────────────────────────────────────── */
static void _free_intcache(void) {
    if (g_intcache) {
        for (uint32_t i = 0; i < g_intcache_sz; ++i)
            Py_XDECREF(g_intcache[i]);
        free(g_intcache);
        g_intcache = NULL;
        g_intcache_sz = 0;
    }
}

static int _build_intcache(uint32_t vsz) {
    _free_intcache();
    g_intcache = (PyObject **)malloc((size_t)vsz * sizeof(PyObject *));
    if (!g_intcache) return -1;
    for (uint32_t i = 0; i < vsz; ++i) {
        g_intcache[i] = PyLong_FromLong((long)i);
        if (!g_intcache[i]) {
            for (uint32_t j = 0; j < i; ++j) Py_DECREF(g_intcache[j]);
            free(g_intcache);
            g_intcache = NULL;
            g_intcache_sz = 0;
            return -1;
        }
    }
    g_intcache_sz = vsz;
    return 0;
}

/* ── Lookup Table Builders ──────────────────────────────────── */
static void _build_isword(void) {
    for (int c = 0; c < 256; ++c) {
        g_isword[c] = ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                       (c >= '0' && c <= '9') || c == '_' || c >= 0x80) ? 1 : 0;
    }
}

static void _build_luts(void) {
    memset(g_can_extend, 0, sizeof(g_can_extend));
    memset(g_cross_after_word, 0, sizeof(g_cross_after_word));
    g_has_space_prefix = 0;
    g_has_caw = 0;

    int32_t root_children[256];
    for (int c = 0; c < 256; ++c) {
        int32_t nx = g_base[0] + c;
        if (nx > 0 && (uint32_t)nx < g_size && g_check[nx] == 0) {
            root_children[c] = nx;
            g_byte_lut[c] = (g_values[nx] != -1) ? g_values[nx] : -1;
        } else {
            root_children[c] = -1;
            g_byte_lut[c] = -1;
        }
    }

    for (int c0 = 0; c0 < 256; ++c0) {
        int32_t nx1 = root_children[c0];
        if (nx1 > 0) {
            int32_t b1 = g_base[nx1];
            for (int c1 = 0; c1 < 256; ++c1) {
                int32_t nx2 = b1 + c1;
                if (nx2 > 0 && (uint32_t)nx2 < g_size && g_check[nx2] == nx1) {
                    g_can_extend[c0] = 1;
                    if (c0 == ' ' && g_isword[c1]) {
                        g_has_space_prefix = 1;
                        break;
                    }
                    if (c0 != ' ') break;
                }
            }
        }
    }

    for (uint32_t i = 1; i < g_size; ++i) {
        int32_t p = g_check[i];
        if (p > 0 && (uint32_t)p < g_size) {
            int32_t c = (int32_t)i - g_base[p];
            if ((uint32_t)c < 256u && !g_isword[c]) {
                int32_t gp = g_check[p];
                if (gp >= 0 && (uint32_t)gp < g_size) {
                    int32_t pc = p - g_base[gp];
                    if ((uint32_t)pc < 256u && g_isword[pc]) {
                        g_cross_after_word[c] = 1;
                        g_has_caw = 1;
                    }
                }
            }
        }
    }

    for (int c = 0; c < 256; ++c) {
        if (!g_isword[c] && !g_can_extend[c]) {
            g_fast_sep_lut[c] = (g_byte_lut[c] >= 0) ? g_byte_lut[c] : g_unk_id;
        } else {
            g_fast_sep_lut[c] = -1;
        }
    }
}

/* ── Hash Functions ─────────────────────────────────────────── */
static inline uint32_t hash16_fast(uint64_t v0, uint64_t v1, size_t wl) {
#if HAVE_X86 && defined(__SSE4_2__)
    uint64_t h0 = __builtin_ia32_crc32di((uint64_t)wl, v0);
    uint64_t h1 = __builtin_ia32_crc32di(0x517cc1b727220a95ULL, v1);
    return (uint32_t)(h0 ^ (h1 * 0x9e3779b1U));
#else
    uint64_t h = v0 ^ (v1 * 1099511628211ULL) ^ ((uint64_t)wl << 56);
    h *= 11400714819323198485ULL;
    return (uint32_t)(h >> 32);
#endif
}

static inline uint64_t word_key(const uint8_t * restrict d, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)d[i];
        h *= 1099511628211ULL;
    }
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return (h & 0x00FFFFFFFFFFFFFFULL) | ((uint64_t)n << 56);
}

/* ── SIMD Scanners ──────────────────────────────────────────── */
#if HAVE_AVX512
static inline uint64_t _wc_mask64(const uint8_t *p) {
    __m512i c = _mm512_loadu_si512((const void *)p);
    __mmask64 m =
        (_mm512_cmpge_epi8_mask(c, _mm512_set1_epi8('A')) & _mm512_cmple_epi8_mask(c, _mm512_set1_epi8('Z'))) |
        (_mm512_cmpge_epi8_mask(c, _mm512_set1_epi8('a')) & _mm512_cmple_epi8_mask(c, _mm512_set1_epi8('z'))) |
        (_mm512_cmpge_epi8_mask(c, _mm512_set1_epi8('0')) & _mm512_cmple_epi8_mask(c, _mm512_set1_epi8('9'))) |
        _mm512_cmpeq_epi8_mask(c, _mm512_set1_epi8('_')) |
        _mm512_cmplt_epi8_mask(c, _mm512_setzero_si512());
    return (uint64_t)m;
}
#endif

#if HAVE_AVX2
static inline uint32_t _wc_mask32(const uint8_t *p) {
    __m256i c = _mm256_loadu_si256((const __m256i *)p);
    __m256i wu = _mm256_and_si256(_mm256_cmpgt_epi8(c, _mm256_set1_epi8('A' - 1)),
                                  _mm256_cmpgt_epi8(_mm256_set1_epi8('Z' + 1), c));
    __m256i wl = _mm256_and_si256(_mm256_cmpgt_epi8(c, _mm256_set1_epi8('a' - 1)),
                                  _mm256_cmpgt_epi8(_mm256_set1_epi8('z' + 1), c));
    __m256i wd = _mm256_and_si256(_mm256_cmpgt_epi8(c, _mm256_set1_epi8('0' - 1)),
                                  _mm256_cmpgt_epi8(_mm256_set1_epi8('9' + 1), c));
    __m256i ws = _mm256_cmpeq_epi8(c, _mm256_set1_epi8('_'));
    __m256i wh = _mm256_cmpgt_epi8(_mm256_setzero_si256(), c);
    return (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(
        _mm256_or_si256(_mm256_or_si256(wu, wl), _mm256_or_si256(wd, ws)), wh));
}

#if !HAVE_AVX512
static inline uint64_t _wc_mask64(const uint8_t *p) {
    uint64_t lo = (uint64_t)_wc_mask32(p);
    uint64_t hi = (uint64_t)_wc_mask32(p + 32);
    return lo | (hi << 32);
}
#endif

static size_t find_nonword(const uint8_t *t, size_t p, size_t n) {
    while (p + 32 <= n) {
        uint32_t b = _wc_mask32(t + p);
        if (b != 0xFFFFFFFFu) return p + (size_t)__builtin_ctz(~b);
        p += 32;
    }
    const uint8_t *iw = g_isword;
    for (; p < n; ++p) { if (!iw[t[p]]) break; }
    return p;
}

static size_t find_word(const uint8_t *t, size_t p, size_t n) {
    while (p + 32 <= n) {
        uint32_t b = _wc_mask32(t + p);
        if (b != 0) return p + (size_t)__builtin_ctz(b);
        p += 32;
    }
    const uint8_t *iw = g_isword;
    for (; p < n; ++p) { if (iw[t[p]]) break; }
    return p;
}
#else
static size_t find_nonword(const uint8_t *t, size_t p, size_t n) {
    const uint8_t *iw = g_isword;
    for (; p < n; ++p) { if (!iw[t[p]]) break; }
    return p;
}

static size_t find_word(const uint8_t *t, size_t p, size_t n) {
    const uint8_t *iw = g_isword;
    for (; p < n; ++p) { if (iw[t[p]]) break; }
    return p;
}
#endif

/* ── DAT Longest-Match ──────────────────────────────────────── */
static inline int dat_match(const uint8_t * restrict t, size_t end, size_t pos,
                            int32_t * restrict out) {
    const int32_t *base = g_base, *check = g_check, *values = g_values;
    uint32_t sz = g_size;
    int32_t node = 0, best = -1;
    int blen = 0;

    if (LIKELY(pos < end)) {
        int32_t nx = base[0] + t[pos];
        if (LIKELY(nx > 0 && (uint32_t)nx < sz && check[nx] == 0)) {
            node = nx;
            int32_t v = values[node];
            if (v != -1) { best = v; blen = 1; }

            for (size_t i = pos + 1; i < end; ++i) {
                nx = base[node] + t[i];
                if (UNLIKELY(nx <= 0 || (uint32_t)nx >= sz || check[nx] != node)) break;
                node = nx;
                v = values[node];
                if (v != -1) { best = v; blen = (int)(i - pos) + 1; }
            }
        }
    }
    *out = best;
    return blen;
}

/* ── Per-Worker State ───────────────────────────────────────── */
typedef struct {
    _Alignas(64) L1Entry l1[L1_TOTAL];
    WCEntry *l2;
    TBuf     out;
    uint32_t wc_gen;
} WorkerCache;

static WorkerCache *g_wcache[MAX_WORKERS + 1];

static WorkerCache *_get_worker_cache(int idx) {
    WorkerCache *wc = g_wcache[idx];
    if (UNLIKELY(!wc)) {
        if (posix_memalign((void **)&wc, 64, sizeof(WorkerCache)) != 0) return NULL;
        memset(wc, 0, sizeof(WorkerCache));
        if (posix_memalign((void **)&wc->l2, 64, L2_TOTAL * sizeof(WCEntry)) != 0) {
            free(wc);
            return NULL;
        }
        memset(wc->l2, 0, L2_TOTAL * sizeof(WCEntry));
        wc->wc_gen = atomic_load_explicit(&g_wc_gen, memory_order_acquire);
        g_wcache[idx] = wc;
    }
    return wc;
}

/* ── Specialized Core Loop ──────────────────────────────────── */
FORCE_INLINE void tokenize_core(const uint8_t * restrict text, size_t len,
                                TBuf * restrict out, WorkerCache * restrict wcache,
                                const int space_prefix, const int has_caw) {
    uint32_t cur_gen = atomic_load_explicit(&g_wc_gen, memory_order_relaxed);
    if (UNLIKELY(wcache->wc_gen != cur_gen)) {
        memset(wcache->l1, 0, sizeof(wcache->l1));
        memset(wcache->l2, 0, L2_TOTAL * sizeof(WCEntry));
        wcache->wc_gen = cur_gen;
    }

    L1Entry * restrict l1 = wcache->l1;
    WCEntry * restrict l2 = wcache->l2;
    const int32_t * restrict blut = g_byte_lut;
    const int32_t * restrict fsep = g_fast_sep_lut;
    const uint8_t * restrict isw_lut = g_isword;
    const uint8_t * restrict ce = g_can_extend;
    const uint8_t * restrict caw = g_cross_after_word;
    const int32_t unk = g_unk_id;

    int32_t * restrict op = out->d + out->n;
    size_t pos = 0;

#if HAVE_AVX2 || HAVE_AVX512
    size_t blk_base = 0;
    size_t blk_end = 0;
    uint64_t blk_mask = 0;
#endif

#define NEXT_WORD_END(start_pos, out_we) do { \
    size_t _sp = (start_pos); \
    if (LIKELY(_sp + 64 <= len)) { \
        if (UNLIKELY(_sp >= blk_end)) { \
            blk_base = _sp; \
            blk_end  = _sp + 64; \
            blk_mask = _wc_mask64(text + _sp); \
        } \
        size_t _off = _sp - blk_base; \
        uint64_t _inv = (~blk_mask) >> _off; \
        if (LIKELY(_inv != 0)) { \
            size_t _tz = (size_t)__builtin_ctzll(_inv); \
            if (LIKELY(_off + _tz < 64)) { \
                (out_we) = _sp + _tz; \
            } else { \
                (out_we) = find_nonword(text, blk_end, len); \
            } \
        } else { \
            (out_we) = find_nonword(text, blk_end, len); \
        } \
    } else { \
        (out_we) = find_nonword(text, _sp, len); \
    } \
} while (0)

#define WORD_LOOKUP_AND_EMIT(ws_val, we_val) do { \
    size_t _ws = (ws_val); \
    size_t _we = (we_val); \
    size_t _wl = _we - _ws; \
    if (LIKELY(_wl <= 16 && _ws + 16 <= len)) { \
        uint64_t _v0, _v1; \
        memcpy(&_v0, text + _ws, 8); \
        memcpy(&_v1, text + _ws + 8, 8); \
        _v0 &= M16[_wl][0]; \
        _v1 &= M16[_wl][1]; \
        uint32_t _h = hash16_fast(_v0, _v1, _wl); \
        L1Entry * restrict _l1e = &l1[_h & L1_SET_MASK]; \
        if (LIKELY(_l1e->v0 == _v0 && _l1e->v1 == _v1 && _l1e->wlen == (uint8_t)_wl)) { \
            uint8_t _nt = _l1e->ntoks; \
            if (LIKELY(_nt == 1)) { \
                *op++ = _l1e->ids[0]; \
            } else { \
                *op++ = _l1e->ids[0]; \
                *op++ = _l1e->ids[1]; \
                if (_nt == 3) *op++ = _l1e->ids[2]; \
            } \
            break; \
        } \
        uint64_t _key = ((uint64_t)_h) | ((uint64_t)_wl << 56) | ((_v0 ^ _v1) << 32); \
        uint32_t _si = (_h ^ (_h >> 15)) & L2_SET_MASK; \
        WCEntry *_e0 = &l2[_si * 2], *_e1 = _e0 + 1; \
        if (LIKELY(_e0->key == _key && _e0->ntoks > 0)) { \
            int _nt = _e0->ntoks; \
            *op++ = _e0->ids[0]; \
            if (_nt >= 2) *op++ = _e0->ids[1]; \
            if (_nt >= 3) *op++ = _e0->ids[2]; \
            if (_nt == 4) *op++ = _e0->ids[3]; \
            if (_nt <= 3) { \
                _l1e->v0 = _v0; _l1e->v1 = _v1; _l1e->wlen = (uint8_t)_wl; _l1e->ntoks = (uint8_t)_nt; \
                _l1e->ids[0] = _e0->ids[0]; _l1e->ids[1] = _e0->ids[1]; _l1e->ids[2] = _e0->ids[2]; \
            } \
            break; \
        } \
        if (UNLIKELY(_e1->key == _key && _e1->ntoks > 0)) { \
            WCEntry _tmp = *_e0; *_e0 = *_e1; *_e1 = _tmp; \
            int _nt = _e0->ntoks; \
            *op++ = _e0->ids[0]; \
            if (_nt >= 2) *op++ = _e0->ids[1]; \
            if (_nt >= 3) *op++ = _e0->ids[2]; \
            if (_nt == 4) *op++ = _e0->ids[3]; \
            if (_nt <= 3) { \
                _l1e->v0 = _v0; _l1e->v1 = _v1; _l1e->wlen = (uint8_t)_wl; _l1e->ntoks = (uint8_t)_nt; \
                _l1e->ids[0] = _e0->ids[0]; _l1e->ids[1] = _e0->ids[1]; _l1e->ids[2] = _e0->ids[2]; \
            } \
            break; \
        } \
        size_t _wp = _ws; \
        int32_t _ts[4] = {-1, -1, -1, -1}; \
        int _cnt = 0; \
        while (_wp < _we) { \
            int32_t _tid; \
            int _ml = dat_match(text, _we, _wp, &_tid); \
            if (_ml > 0) { *op++ = _tid; if (_cnt < 4) _ts[_cnt] = _tid; _cnt++; _wp += (size_t)_ml; } \
            else         { *op++ = unk;  if (_cnt < 4) _ts[_cnt] = unk;  _cnt++; _wp++; } \
        } \
        *_e1 = *_e0; \
        _e0->key = _key; \
        if (_cnt >= 1 && _cnt <= 4) { \
            _e0->ntoks = _cnt; \
            _e0->ids[0] = _ts[0]; _e0->ids[1] = _ts[1]; _e0->ids[2] = _ts[2]; _e0->ids[3] = _ts[3]; \
            if (_cnt <= 3) { \
                _l1e->v0 = _v0; _l1e->v1 = _v1; _l1e->wlen = (uint8_t)_wl; _l1e->ntoks = (uint8_t)_cnt; \
                _l1e->ids[0] = _ts[0]; _l1e->ids[1] = _ts[1]; _l1e->ids[2] = _ts[2]; \
            } \
        } else { \
            _e0->ntoks = 0; \
        } \
    } else if (_wl <= MAX_WORD_LEN) { \
        uint64_t _key = word_key(text + _ws, _wl); \
        uint32_t _si = (uint32_t)((_key * 11400714819323198485ULL) >> 48) & L2_SET_MASK; \
        WCEntry *_e0 = &l2[_si * 2], *_e1 = _e0 + 1; \
        if (LIKELY(_e0->key == _key && _e0->ntoks > 0)) { \
            int _nt = _e0->ntoks; \
            for (int _k = 0; _k < _nt; ++_k) *op++ = _e0->ids[_k]; \
            break; \
        } \
        if (UNLIKELY(_e1->key == _key && _e1->ntoks > 0)) { \
            WCEntry _tmp = *_e0; *_e0 = *_e1; *_e1 = _tmp; \
            int _nt = _e0->ntoks; \
            for (int _k = 0; _k < _nt; ++_k) *op++ = _e0->ids[_k]; \
            break; \
        } \
        size_t _wp = _ws; \
        int32_t _ts[4] = {-1, -1, -1, -1}; \
        int _cnt = 0; \
        while (_wp < _we) { \
            int32_t _tid; \
            int _ml = dat_match(text, _we, _wp, &_tid); \
            if (_ml > 0) { *op++ = _tid; if (_cnt < 4) _ts[_cnt] = _tid; _cnt++; _wp += (size_t)_ml; } \
            else         { *op++ = unk;  if (_cnt < 4) _ts[_cnt] = unk;  _cnt++; _wp++; } \
        } \
        *_e1 = *_e0; \
        _e0->key = _key; \
        _e0->ntoks = (_cnt >= 1 && _cnt <= 4) ? _cnt : 0; \
        _e0->ids[0] = _ts[0]; _e0->ids[1] = _ts[1]; _e0->ids[2] = _ts[2]; _e0->ids[3] = _ts[3]; \
    } else { \
        size_t _wp = _ws; \
        while (_wp < _we) { \
            int32_t _tid; \
            int _ml = dat_match(text, _we, _wp, &_tid); \
            if (_ml > 0) { *op++ = _tid; _wp += (size_t)_ml; } \
            else         { *op++ = unk;  _wp++; } \
        } \
    } \
} while (0)

    while (pos < len) {
        uint8_t c0 = text[pos];

        if (space_prefix && LIKELY(c0 == ' ' && pos + 1 < len && isw_lut[text[pos + 1]])) {
            size_t ws = pos;
            size_t we;
#if HAVE_AVX2 || HAVE_AVX512
            NEXT_WORD_END(ws + 2, we);
#else
            we = find_nonword(text, ws + 2, len);
#endif
            if (has_caw && UNLIKELY(we < len && caw[text[we]])) {
                size_t wp = ws;
                while (wp < we) {
                    int32_t tid;
                    int ml = dat_match(text, len, wp, &tid);
                    if (ml > 0) { *op++ = tid; wp += (size_t)ml; }
                    else        { *op++ = unk; wp++; }
                }
                pos = wp;
                continue;
            }
            pos = we;
            do {
                WORD_LOOKUP_AND_EMIT(ws, we);
            } while (0);
            continue;
        }

        if (isw_lut[c0]) {
            size_t ws = pos;
            size_t we;
#if HAVE_AVX2 || HAVE_AVX512
            NEXT_WORD_END(ws + 1, we);
#else
            we = find_nonword(text, ws + 1, len);
#endif
            if (has_caw && UNLIKELY(we < len && caw[text[we]])) {
                size_t wp = ws;
                while (wp < we) {
                    int32_t tid;
                    int ml = dat_match(text, len, wp, &tid);
                    if (ml > 0) { *op++ = tid; wp += (size_t)ml; }
                    else        { *op++ = unk; wp++; }
                }
                pos = wp;
                continue;
            }
            pos = we;
            do {
                WORD_LOOKUP_AND_EMIT(ws, we);
            } while (0);

            if (!space_prefix) {
                int32_t sep;
                while (LIKELY(pos < len) && (sep = fsep[text[pos]]) >= 0) {
                    *op++ = sep;
                    pos++;
                }
            }
        } else {
            int32_t sep0 = fsep[c0];
            if (sep0 >= 0) {
                *op++ = sep0;
                pos++;
                int32_t sep;
                while (LIKELY(pos < len) && (sep = fsep[text[pos]]) >= 0) {
                    *op++ = sep;
                    pos++;
                }
            } else {
                size_t ne = find_word(text, pos, len);
                size_t wp = pos;
                while (wp < ne) {
                    if (space_prefix && text[wp] == ' ' && wp + 1 == ne && ne < len && isw_lut[text[ne]]) {
                        break;
                    }
                    uint8_t cx = text[wp];
                    if (!ce[cx]) {
                        int32_t lt = blut[cx];
                        *op++ = (lt >= 0) ? lt : unk;
                        wp++;
                    } else {
                        int32_t tid;
                        int ml = dat_match(text, len, wp, &tid);
                        if (ml > 0) { *op++ = tid; wp += (size_t)ml; }
                        else        { *op++ = unk; wp++; }
                    }
                }
                pos = wp;
            }
        }
    }

#undef WORD_LOOKUP_AND_EMIT
#undef NEXT_WORD_END

    out->n = (size_t)(op - out->d);
}

static void tokenize_one(const uint8_t * restrict text, size_t len,
                         TBuf * restrict out, WorkerCache * restrict wcache) {
    if (g_has_space_prefix) {
        if (UNLIKELY(g_has_caw)) tokenize_core(text, len, out, wcache, 1, 1);
        else                     tokenize_core(text, len, out, wcache, 1, 0);
    } else {
        if (UNLIKELY(g_has_caw)) tokenize_core(text, len, out, wcache, 0, 1);
        else                     tokenize_core(text, len, out, wcache, 0, 0);
    }
}

/* ── Output Converters ──────────────────────────────────────── */
static PyObject *tb_to_pylist(const TBuf *b) {
    Py_ssize_t n = (Py_ssize_t)b->n;
    PyObject *lst = PyList_New(n);
    if (!lst) return NULL;
    const int32_t *ids = b->d;
    uint32_t csz = g_intcache_sz;
    PyObject **ic = g_intcache;
    Py_ssize_t i = 0;

    for (; i + 4 <= n; i += 4) {
        int32_t id0 = ids[i], id1 = ids[i + 1], id2 = ids[i + 2], id3 = ids[i + 3];
        if (LIKELY((uint32_t)id0 < csz && (uint32_t)id1 < csz &&
                   (uint32_t)id2 < csz && (uint32_t)id3 < csz)) {
            PyObject *v0 = ic[id0], *v1 = ic[id1], *v2 = ic[id2], *v3 = ic[id3];
            Py_INCREF(v0); Py_INCREF(v1); Py_INCREF(v2); Py_INCREF(v3);
            PyList_SET_ITEM(lst, i,     v0);
            PyList_SET_ITEM(lst, i + 1, v1);
            PyList_SET_ITEM(lst, i + 2, v2);
            PyList_SET_ITEM(lst, i + 3, v3);
        } else {
            for (int k = 0; k < 4; ++k) {
                int32_t id = ids[i + k];
                PyObject *v = ((uint32_t)id < csz) ? (Py_INCREF(ic[id]), ic[id])
                                                   : PyLong_FromLong((long)id);
                if (!v) { Py_DECREF(lst); return NULL; }
                PyList_SET_ITEM(lst, i + k, v);
            }
        }
    }
    for (; i < n; ++i) {
        int32_t id = ids[i];
        PyObject *v;
        if (LIKELY((uint32_t)id < csz)) { v = ic[id]; Py_INCREF(v); }
        else { v = PyLong_FromLong((long)id); if (!v) { Py_DECREF(lst); return NULL; } }
        PyList_SET_ITEM(lst, i, v);
    }
    return lst;
}

/* ── Persistent Worker Pool ─────────────────────────────────── */
typedef enum {
    JOB_NONE = 0,
    JOB_SPLIT_TOK,
    JOB_PARALLEL_COPY,
    JOB_BATCH_TOK,
    JOB_SHUTDOWN
} JobKind;

typedef struct {
    _Alignas(64) const uint8_t *text;
    size_t         len;
    size_t         out_offset;
    int32_t       *copy_dst;
    int            kind;
    atomic_uint    req_gen;
    atomic_uint    done_gen;
    atomic_int     sleeping;
    sem_t          sem_wake;
} WorkerTask;

static int            g_num_workers = 0;
static pthread_t      g_worker_tids[MAX_WORKERS];
static WorkerTask     g_tasks[MAX_WORKERS + 1];

static const char   **g_batch_txts = NULL;
static Py_ssize_t    *g_batch_lens = NULL;
static TBuf          *g_batch_bufs = NULL;
static Py_ssize_t     g_batch_n    = 0;
static atomic_size_t  g_batch_cur  = 0;

static int            g_pool_started = 0;

static void _exec_worker_job(int wid, int kind) {
    WorkerCache *wc = _get_worker_cache(wid);
    if (kind == JOB_SPLIT_TOK) {
        WorkerTask *t = &g_tasks[wid];
        if (t->len > 0 && wc) {
            wc->out.n = 0;
            if (tb_ensure(&wc->out, t->len + 8) == 0) {
                tokenize_one(t->text, t->len, &wc->out, wc);
            }
        } else if (wc) {
            wc->out.n = 0;
        }
    } else if (kind == JOB_PARALLEL_COPY) {
        WorkerTask *t = &g_tasks[wid];
        if (wc && wc->out.n > 0 && t->copy_dst) {
            memcpy(t->copy_dst + t->out_offset, wc->out.d, wc->out.n * sizeof(int32_t));
        }
    } else if (kind == JOB_BATCH_TOK) {
        for (;;) {
            size_t idx = atomic_fetch_add_explicit(&g_batch_cur, 1, memory_order_relaxed);
            if (idx >= (size_t)g_batch_n) break;
            size_t blen = (size_t)g_batch_lens[idx];
            TBuf *b = &g_batch_bufs[idx];
            b->n = 0;
            if (blen > 0 && wc) {
                b->d = (int32_t *)malloc((blen + 8) * sizeof(int32_t));
                b->cap = b->d ? (blen + 8) : 0;
                if (b->d) tokenize_one((const uint8_t *)g_batch_txts[idx], blen, b, wc);
            }
        }
    }
}

static void *_pool_thread_fn(void *arg) {
    int wid = (int)(intptr_t)arg;
    WorkerTask *t = &g_tasks[wid];
    (void)_get_worker_cache(wid);
    uint32_t seen_gen = 0;

    for (;;) {
        uint32_t target = seen_gen + 1;
        for (int s = 0; s < SPIN_ITERS; ++s) {
            if (atomic_load_explicit(&t->req_gen, memory_order_acquire) >= target) goto have_job;
#if HAVE_X86
            _mm_pause();
#endif
        }

        atomic_store_explicit(&t->sleeping, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&t->req_gen, memory_order_seq_cst) >= target) {
            atomic_store_explicit(&t->sleeping, 0, memory_order_relaxed);
            goto have_job;
        }
        while (atomic_load_explicit(&t->req_gen, memory_order_acquire) < target) {
            sem_wait(&t->sem_wake);
        }
        atomic_store_explicit(&t->sleeping, 0, memory_order_relaxed);

have_job:
        seen_gen = target;
        int kind = t->kind;
        if (kind == JOB_SHUTDOWN) return NULL;
        _exec_worker_job(wid, kind);
        atomic_store_explicit(&t->done_gen, seen_gen, memory_order_release);
    }
}

static void _stop_pool(void) {
    if (!g_pool_started) return;
    for (int i = 1; i <= g_num_workers; ++i) {
        WorkerTask *t = &g_tasks[i];
        uint32_t next_gen = atomic_load_explicit(&t->req_gen, memory_order_relaxed) + 1;
        t->kind = JOB_SHUTDOWN;
        atomic_store_explicit(&t->req_gen, next_gen, memory_order_seq_cst);
        sem_post(&t->sem_wake);
    }
    for (int i = 0; i < g_num_workers; ++i) {
        pthread_join(g_worker_tids[i], NULL);
        sem_destroy(&g_tasks[i + 1].sem_wake);
    }
    g_pool_started = 0;
    g_num_workers = 0;
    for (int i = 0; i <= MAX_WORKERS; ++i) {
        if (g_wcache[i]) {
            tb_free(&g_wcache[i]->out);
            free(g_wcache[i]->l2);
            free(g_wcache[i]);
            g_wcache[i] = NULL;
        }
    }
}

static int _detect_available_cpus(void) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        int c = CPU_COUNT(&set);
        if (c >= 1) return c;
    }
    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    return (nprocs > 1) ? (int)nprocs : 1;
}

static void _start_pool(void) {
    if (g_pool_started) return;

    int avail = _detect_available_cpus();
    int target = (avail > 1) ? (avail - 1) : 0;
    const char *env_t = getenv("CRAYON_THREADS");
    if (env_t && env_t[0]) {
        int req = atoi(env_t);
        if (req >= 1) target = req - 1;
    }
    if (target > MAX_WORKERS) target = MAX_WORKERS;
    if (target < 0) target = 0;

    (void)_get_worker_cache(0);
    g_num_workers = 0;
    for (int i = 1; i <= target; ++i) {
        WorkerTask *t = &g_tasks[i];
        atomic_init(&t->req_gen, 0);
        atomic_init(&t->done_gen, 0);
        atomic_init(&t->sleeping, 0);
        sem_init(&t->sem_wake, 0, 0);
        if (pthread_create(&g_worker_tids[g_num_workers], NULL, _pool_thread_fn, (void *)(intptr_t)i) != 0) {
            sem_destroy(&t->sem_wake);
            break;
        }
        g_num_workers++;
    }
    g_pool_started = 1;
    Py_AtExit(_stop_pool);
}

static void _dispatch_pool(int kind, int n_workers) {
    for (int i = 1; i <= n_workers; ++i) {
        WorkerTask *t = &g_tasks[i];
        uint32_t next_gen = atomic_load_explicit(&t->req_gen, memory_order_relaxed) + 1;
        t->kind = kind;
        atomic_store_explicit(&t->req_gen, next_gen, memory_order_seq_cst);
        if (atomic_load_explicit(&t->sleeping, memory_order_seq_cst)) {
            sem_post(&t->sem_wake);
        }
    }

    _exec_worker_job(0, kind);

    for (int i = 1; i <= n_workers; ++i) {
        uint32_t want = atomic_load_explicit(&g_tasks[i].req_gen, memory_order_relaxed);
        while (atomic_load_explicit(&g_tasks[i].done_gen, memory_order_acquire) != want) {
#if HAVE_X86
            _mm_pause();
#endif
        }
    }
}

static size_t split_at_ws_safe(const uint8_t *t, size_t target, size_t len) {
    if (target >= len) return len;
    size_t p = target;
    size_t lo = (target > 128) ? target - 128 : 1;
    if (g_has_space_prefix) {
        while (p > lo) {
            if (t[p] == ' ' && t[p - 1] != ' ') return p;
            if (t[p - 1] == '\n' || t[p - 1] == '\t' || t[p - 1] == '\r') return p;
            p--;
        }
    } else {
        while (p > lo) {
            if (t[p] == ' ' || t[p] == '\n' || t[p] == '\t' || t[p] == '\r') return p + 1;
            p--;
        }
    }
    return target;
}

static int tokenize_parallel(const uint8_t *text, size_t len, int *out_threads, size_t *out_total) {
    int max_t = g_num_workers + 1;
    size_t thresh = (max_t <= 2) ? (256 * 1024) : (32 * 1024);
    int n_threads = (len >= thresh) ? (int)(len / MIN_CHUNK_BYTES) : 1;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > max_t) n_threads = max_t;

    if (n_threads == 1) {
        WorkerCache *wc0 = _get_worker_cache(0);
        if (!wc0) return -1;
        wc0->out.n = 0;
        if (tb_ensure(&wc0->out, len + 8) != 0) return -1;
        tokenize_one(text, len, &wc0->out, wc0);
        *out_threads = 1;
        *out_total = wc0->out.n;
        return 0;
    }

    size_t prev = 0;
    int actual = 0;
    for (int i = 0; i < n_threads; ++i) {
        size_t end = (i == n_threads - 1)
                         ? len
                         : split_at_ws_safe(text, ((size_t)(i + 1) * len) / (size_t)n_threads, len);
        if (end < prev) end = prev;
        g_tasks[i].text = text + prev;
        g_tasks[i].len = end - prev;
        prev = end;
        actual = i + 1;
        if (prev >= len) break;
    }

    _dispatch_pool(JOB_SPLIT_TOK, actual - 1);

    size_t total = 0;
    for (int i = 0; i < actual; ++i) {
        WorkerCache *wc = _get_worker_cache(i);
        g_tasks[i].out_offset = total;
        total += wc ? wc->out.n : 0;
    }
    *out_threads = actual;
    *out_total = total;
    return 0;
}

/* ── Python API: load_dat ───────────────────────────────────── */
static PyObject *py_load_dat(PyObject *self, PyObject *args) {
    PyObject *buf_obj = NULL;
    int unk_id = 1;
    if (!PyArg_ParseTuple(args, "O|i", &buf_obj, &unk_id)) return NULL;

    if (g_pybuf_held) { PyBuffer_Release(&g_pybuf); g_pybuf_held = 0; }
    Py_XDECREF(g_buf_owner);
    g_buf_owner = NULL;

    if (PyObject_GetBuffer(buf_obj, &g_pybuf, PyBUF_SIMPLE) != 0) {
        PyErr_SetString(PyExc_TypeError, "Expected buffer");
        return NULL;
    }
    g_pybuf_held = 1;
    Py_INCREF(buf_obj);
    g_buf_owner = buf_obj;

    const char *raw = (const char *)g_pybuf.buf;
    Py_ssize_t bl = g_pybuf.len;
    if (bl < 12 || memcmp(raw, "CRAY", 4) != 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid DAT magic");
        return NULL;
    }
    uint32_t sz = *(const uint32_t *)(raw + 8);
    if ((size_t)bl < 12 + (size_t)sz * 12) {
        PyErr_SetString(PyExc_ValueError, "DAT too small");
        return NULL;
    }

    const char *arr = raw + 12;
    size_t ab = (size_t)sz * 4;
    g_base   = (const int32_t *)(arr);
    g_check  = (const int32_t *)(arr + ab);
    g_values = (const int32_t *)(arr + 2 * ab);
    g_size   = sz;
    g_unk_id = unk_id;

    _build_isword();
    _build_luts();

    int32_t maxv = 0;
    for (uint32_t i = 0; i < sz; ++i) {
        if (g_values[i] > maxv) maxv = g_values[i];
    }
    if (_build_intcache((uint32_t)(maxv + 2)) != 0) return PyErr_NoMemory();

    atomic_fetch_add_explicit(&g_wc_gen, 1, memory_order_acq_rel);
    _start_pool();
    return PyLong_FromUnsignedLong(sz);
}

/* ── Python API: tokenize (METH_O for minimal call overhead) ── */
static PyObject *py_tokenize(PyObject *self, PyObject *arg) {
    if (UNLIKELY(!PyUnicode_Check(arg))) {
        PyErr_SetString(PyExc_TypeError, "Expected str");
        return NULL;
    }
    if (UNLIKELY(!g_size)) {
        PyErr_SetString(PyExc_RuntimeError, "call load_dat() first");
        return NULL;
    }
    Py_ssize_t len = 0;
    const char *text = PyUnicode_AsUTF8AndSize(arg, &len);
    if (UNLIKELY(!text)) return NULL;

    int n_threads = 1;
    size_t total_n = 0;
    int rc = 0;

    Py_BEGIN_ALLOW_THREADS
    rc = tokenize_parallel((const uint8_t *)text, (size_t)len, &n_threads, &total_n);
    Py_END_ALLOW_THREADS

    if (rc != 0) return PyErr_NoMemory();

    npy_intp dims[1] = {(npy_intp)total_n};
    PyObject *arr = PyArray_SimpleNew(1, dims, NPY_INT32);
    if (!arr) return NULL;
    if (total_n == 0) return arr;

    int32_t *dst = (int32_t *)PyArray_DATA((PyArrayObject *)arr);
    if (n_threads == 1) {
        memcpy(dst, _get_worker_cache(0)->out.d, total_n * sizeof(int32_t));
    } else if (total_n < 65536) {
        for (int i = 0; i < n_threads; ++i) {
            WorkerCache *wc = _get_worker_cache(i);
            if (wc && wc->out.n > 0) {
                memcpy(dst + g_tasks[i].out_offset, wc->out.d, wc->out.n * sizeof(int32_t));
            }
        }
    } else {
        Py_BEGIN_ALLOW_THREADS
        for (int i = 0; i < n_threads; ++i) g_tasks[i].copy_dst = dst;
        _dispatch_pool(JOB_PARALLEL_COPY, n_threads - 1);
        Py_END_ALLOW_THREADS
    }
    return arr;
}

static PyObject *py_tokenize_to_list(PyObject *self, PyObject *arg) {
    if (UNLIKELY(!PyUnicode_Check(arg))) {
        PyErr_SetString(PyExc_TypeError, "Expected str");
        return NULL;
    }
    if (UNLIKELY(!g_size)) {
        PyErr_SetString(PyExc_RuntimeError, "call load_dat() first");
        return NULL;
    }
    Py_ssize_t len = 0;
    const char *text = PyUnicode_AsUTF8AndSize(arg, &len);
    if (UNLIKELY(!text)) return NULL;

    int n_threads = 1;
    size_t total_n = 0;
    int rc = 0;

    Py_BEGIN_ALLOW_THREADS
    rc = tokenize_parallel((const uint8_t *)text, (size_t)len, &n_threads, &total_n);
    Py_END_ALLOW_THREADS

    if (rc != 0) return PyErr_NoMemory();
    if (n_threads == 1) return tb_to_pylist(&_get_worker_cache(0)->out);

    PyObject *lst = PyList_New((Py_ssize_t)total_n);
    if (!lst) return NULL;
    uint32_t csz = g_intcache_sz;
    PyObject **ic = g_intcache;
    Py_ssize_t out_i = 0;
    for (int t = 0; t < n_threads; ++t) {
        WorkerCache *wc = _get_worker_cache(t);
        const int32_t *ids = wc->out.d;
        Py_ssize_t cn = (Py_ssize_t)wc->out.n;
        for (Py_ssize_t k = 0; k < cn; ++k) {
            int32_t id = ids[k];
            PyObject *v;
            if (LIKELY((uint32_t)id < csz)) { v = ic[id]; Py_INCREF(v); }
            else { v = PyLong_FromLong((long)id); if (!v) { Py_DECREF(lst); return NULL; } }
            PyList_SET_ITEM(lst, out_i++, v);
        }
    }
    return lst;
}

static PyObject *py_tokenize_batch_impl(PyObject *sl, int as_list) {
    if (!g_size) { PyErr_SetString(PyExc_RuntimeError, "call load_dat() first"); return NULL; }
    Py_ssize_t n = PyList_GET_SIZE(sl);
    if (!n) return PyList_New(0);

    const char **txts = (const char **)malloc((size_t)n * sizeof(char *));
    Py_ssize_t  *lens = (Py_ssize_t *)malloc((size_t)n * sizeof(Py_ssize_t));
    if (!txts || !lens) { free(txts); free(lens); return PyErr_NoMemory(); }

    size_t total_bytes = 0;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *it = PyList_GET_ITEM(sl, i);
        if (!PyUnicode_Check(it)) {
            free(txts); free(lens);
            PyErr_Format(PyExc_TypeError, "Item %zd not str", i);
            return NULL;
        }
        txts[i] = PyUnicode_AsUTF8AndSize(it, &lens[i]);
        if (!txts[i]) { free(txts); free(lens); return NULL; }
        total_bytes += (size_t)lens[i];
    }

    TBuf *bufs = (TBuf *)calloc((size_t)n, sizeof(TBuf));
    if (!bufs) { free(txts); free(lens); return PyErr_NoMemory(); }

    Py_BEGIN_ALLOW_THREADS
    if (g_num_workers > 0 && n > 1 && total_bytes >= 128 * 1024) {
        int nw = (n - 1 < g_num_workers) ? (int)(n - 1) : g_num_workers;
        g_batch_txts = txts;
        g_batch_lens = lens;
        g_batch_bufs = bufs;
        g_batch_n = n;
        atomic_store_explicit(&g_batch_cur, 0, memory_order_release);
        _dispatch_pool(JOB_BATCH_TOK, nw);
    } else {
        WorkerCache *wc0 = _get_worker_cache(0);
        for (Py_ssize_t i = 0; i < n; ++i) {
            size_t blen = (size_t)lens[i];
            if (blen > 0 && wc0) {
                bufs[i].d = (int32_t *)malloc((blen + 8) * sizeof(int32_t));
                bufs[i].cap = bufs[i].d ? (blen + 8) : 0;
                if (bufs[i].d) tokenize_one((const uint8_t *)txts[i], blen, &bufs[i], wc0);
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyObject *res = PyList_New(n);
    if (!res) {
        for (Py_ssize_t i = 0; i < n; ++i) tb_free(&bufs[i]);
        free(bufs); free(txts); free(lens);
        return NULL;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *sub;
        if (as_list) {
            sub = tb_to_pylist(&bufs[i]);
        } else {
            npy_intp dims[1] = {(npy_intp)bufs[i].n};
            sub = PyArray_SimpleNew(1, dims, NPY_INT32);
            if (sub && bufs[i].n) {
                memcpy(PyArray_DATA((PyArrayObject *)sub), bufs[i].d, bufs[i].n * 4);
            }
        }
        tb_free(&bufs[i]);
        if (!sub) {
            Py_DECREF(res);
            for (Py_ssize_t j = i + 1; j < n; ++j) tb_free(&bufs[j]);
            free(bufs); free(txts); free(lens);
            return NULL;
        }
        PyList_SET_ITEM(res, i, sub);
    }
    free(bufs); free(txts); free(lens);
    return res;
}

static PyObject *py_tokenize_batch(PyObject *self, PyObject *arg) {
    if (!PyList_Check(arg)) { PyErr_SetString(PyExc_TypeError, "Expected list[str]"); return NULL; }
    return py_tokenize_batch_impl(arg, 0);
}

static PyObject *py_tokenize_batch_to_list(PyObject *self, PyObject *arg) {
    if (!PyList_Check(arg)) { PyErr_SetString(PyExc_TypeError, "Expected list[str]"); return NULL; }
    return py_tokenize_batch_impl(arg, 1);
}

static PyObject *py_get_hardware_info(PyObject *self, PyObject *args) {
    char brand[49] = {0};
#if HAVE_X86
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid_max(0x80000000u, NULL) >= 0x80000004u) {
        __get_cpuid(0x80000002u, &a, &b, &c, &d);
        memcpy(brand,      &a, 4); memcpy(brand + 4,  &b, 4); memcpy(brand + 8,  &c, 4); memcpy(brand + 12, &d, 4);
        __get_cpuid(0x80000003u, &a, &b, &c, &d);
        memcpy(brand + 16, &a, 4); memcpy(brand + 20, &b, 4); memcpy(brand + 24, &c, 4); memcpy(brand + 28, &d, 4);
        __get_cpuid(0x80000004u, &a, &b, &c, &d);
        memcpy(brand + 32, &a, 4); memcpy(brand + 36, &b, 4); memcpy(brand + 40, &c, 4); memcpy(brand + 44, &d, 4);
    }
    size_t e = strlen(brand);
    while (e > 0 && brand[e - 1] == ' ') e--;
    brand[e] = '\0';
#endif
    if (!brand[0]) strcpy(brand, "Unknown CPU");
    char info[320];
    snprintf(info, sizeof(info), "%s [Turbo/v6.1/%s/Pool=%d intcache=%u]",
             brand,
#if HAVE_AVX512
             "AVX-512",
#elif HAVE_AVX2
             "AVX2",
#else
             "Scalar",
#endif
             g_num_workers + 1,
             g_intcache_sz);
    return PyUnicode_FromString(info);
}

static PyMethodDef methods[] = {
    {"load_dat",               py_load_dat,               METH_VARARGS, "Load DAT binary buffer"},
    {"tokenize",               py_tokenize,               METH_O,       "Tokenize str -> numpy.ndarray[int32]"},
    {"tokenize_to_list",       py_tokenize_to_list,       METH_O,       "Tokenize str -> list[int]"},
    {"tokenize_batch",         py_tokenize_batch,         METH_O,       "Batch tokenize -> list[numpy.ndarray[int32]]"},
    {"tokenize_batch_to_list", py_tokenize_batch_to_list, METH_O,       "Batch tokenize -> list[list[int]]"},
    {"get_hardware_info",      py_get_hardware_info,      METH_NOARGS,  "Get CPU hardware telemetry"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "crayon_turbo",
    "CRAYON Turbo Engine v6.1",
    -1,
    methods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit_crayon_turbo(void) {
    import_array();
    return PyModule_Create(&moduledef);
}

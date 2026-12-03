/*
 * CRAYON TURBO ENGINE v6.3
 * High-throughput SIMD (AVX2) + Multi-Worker DAT Tokenizer.
 */

#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #include <malloc.h>
  static inline void *crayon_aligned_alloc(size_t align, size_t sz) { return _aligned_malloc(sz, align); }
  static inline void  crayon_aligned_free(void *ptr) { _aligned_free(ptr); }
  typedef CRITICAL_SECTION CrayonMutex;
  #define CRAYON_MUTEX_INIT(m)   InitializeCriticalSection(m)
  #define CRAYON_MUTEX_LOCK(m)   EnterCriticalSection(m)
  #define CRAYON_MUTEX_UNLOCK(m) LeaveCriticalSection(m)
  typedef HANDLE CrayonThread;
  typedef HANDLE CrayonSem;
  static inline void crayon_sem_init(CrayonSem *s) { *s = CreateSemaphoreA(NULL, 0, 1024, NULL); }
  static inline void crayon_sem_post(CrayonSem *s) { ReleaseSemaphore(*s, 1, NULL); }
  static inline void crayon_sem_wait(CrayonSem *s) { WaitForSingleObject(*s, INFINITE); }
  static inline void crayon_sem_destroy(CrayonSem *s) { if (*s) { CloseHandle(*s); *s = NULL; } }
#else
  static inline void *crayon_aligned_alloc(size_t align, size_t sz) {
      void *ptr = NULL;
      return (posix_memalign(&ptr, align, sz) == 0) ? ptr : NULL;
  }
  static inline void  crayon_aligned_free(void *ptr) { free(ptr); }
  #include <pthread.h>
  #include <sched.h>
  #include <unistd.h>
  typedef pthread_mutex_t CrayonMutex;
  #define CRAYON_MUTEX_LOCK(m)   pthread_mutex_lock(m)
  #define CRAYON_MUTEX_UNLOCK(m) pthread_mutex_unlock(m)
  typedef pthread_t CrayonThread;
  typedef struct { pthread_mutex_t m; pthread_cond_t c; int v; } CrayonSem;
  static inline void crayon_sem_init(CrayonSem *s) {
      pthread_mutex_init(&s->m, NULL); pthread_cond_init(&s->c, NULL); s->v = 0;
  }
  static inline void crayon_sem_post(CrayonSem *s) {
      pthread_mutex_lock(&s->m); s->v++; pthread_cond_signal(&s->c); pthread_mutex_unlock(&s->m);
  }
  static inline void crayon_sem_wait(CrayonSem *s) {
      pthread_mutex_lock(&s->m); while (s->v <= 0) pthread_cond_wait(&s->c, &s->m); s->v--; pthread_mutex_unlock(&s->m);
  }
  static inline void crayon_sem_destroy(CrayonSem *s) {
      pthread_cond_destroy(&s->c); pthread_mutex_destroy(&s->m);
  }
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
  #define HAVE_X86 1
  #ifdef _MSC_VER
    #include <intrin.h>
  #else
    #include <cpuid.h>
  #endif
  #include <immintrin.h>
  #ifdef __AVX2__
    #define HAVE_AVX2 1
  #else
    #define HAVE_AVX2 0
  #endif
#else
  #define HAVE_X86 0
  #define HAVE_AVX2 0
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

static inline unsigned crayon_ctz32(uint32_t x) {
#ifdef _MSC_VER
    unsigned long idx = 0; _BitScanForward(&idx, x); return (unsigned)idx;
#else
    return (unsigned)__builtin_ctz(x);
#endif
}
static inline unsigned crayon_ctz64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx = 0; _BitScanForward64(&idx, x); return (unsigned)idx;
#else
    return (unsigned)__builtin_ctzll(x);
#endif
}

#define L1_SETS         1024u
#define L1_SET_MASK     (L1_SETS - 1u)
#define L2_SETS_SHIFT   15
#define L2_SETS         (1u << L2_SETS_SHIFT)
#define L2_SET_MASK     (L2_SETS - 1u)
#define WC_WAYS         2u
#define L1_TOTAL        L1_SETS
#define L2_TOTAL        (L2_SETS * WC_WAYS)

#define PHRASE_SETS     4096u
#define PHRASE_MASK     (PHRASE_SETS - 1u)
#define PHRASE_WAYS     2u
#define PHRASE_TOTAL    (PHRASE_SETS * PHRASE_WAYS)
#define PHRASE_MAX_LEN  24u
#define PHRASE_MAX_TOKS 8u
#define EXT_WORD_BIT    0x8000u

#define MAX_WORD_LEN    128
#define MAX_WORKERS     64
#define MIN_CHUNK_BYTES (32 * 1024)
#define SPIN_ITERS      80000
#define STACK_TOK_CAP   16384u

typedef struct {
    int32_t  base;
    int32_t  check;
    int32_t  value;
    uint16_t nwc_mask;
    uint16_t _pad;
} DATNode;

typedef struct {
    int32_t  node;
    int32_t  best;
    uint16_t best_nwc;
    uint8_t  blen;
    uint8_t  _pad;
} Root2;

typedef struct {
    uint64_t v0;
    uint64_t v1;
    int32_t  ids[3];
    uint8_t  ntoks;
    uint8_t  wlen;
    uint16_t nwc_mask;
} L1Entry;

typedef struct {
    uint64_t key;
    int32_t  ids[4];
    int32_t  ntoks;
    uint32_t nwc_mask;
} WCEntry;

typedef struct {
    int32_t *d;
    size_t   n;
    size_t   cap;
} TBuf;

typedef struct {
    _Alignas(64) uint8_t bytes[24];
    uint32_t len_mask;
    uint8_t  clen;
    uint8_t  ntoks;
    uint16_t last_nwc;
    int32_t  ids[8];
} PhraseEntry;

typedef struct {
    DATNode       *nodes;
    Root2         *root2;
    uint32_t       size;
    int32_t        unk_id;
    uint8_t        has_space_prefix;
    uint8_t        has_caw;
    uint64_t       state_id;
    int32_t        byte_lut[256];
    int32_t        fast_sep_lut[256];
    uint16_t       nwc_bit[256];
    uint16_t       cross_bit[256];
    uint8_t        isword[256];
    uint8_t        can_extend[256];
    uint8_t        cross_after_word[256];
    uint64_t       pair_bits[256][4];
    Py_buffer      pybuf;
    int            pybuf_held;
    PyObject      *buf_owner;
    PyObject     **intcache;
    uint32_t       intcache_sz;
} TurboState;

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

static TurboState            g_default_state = {0};
static atomic_uint_fast64_t  g_next_state_id = 1;
#ifdef _WIN32
static CrayonMutex           g_pool_mutex;
static INIT_ONCE             g_pool_mutex_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK _init_pool_mutex_cb(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c; CRAYON_MUTEX_INIT(&g_pool_mutex); return TRUE;
}
#define POOL_LOCK()   do { InitOnceExecuteOnce(&g_pool_mutex_once, _init_pool_mutex_cb, NULL, NULL); CRAYON_MUTEX_LOCK(&g_pool_mutex); } while(0)
#define POOL_UNLOCK() CRAYON_MUTEX_UNLOCK(&g_pool_mutex)
#else
static CrayonMutex           g_pool_mutex = PTHREAD_MUTEX_INITIALIZER;
#define POOL_LOCK()   CRAYON_MUTEX_LOCK(&g_pool_mutex)
#define POOL_UNLOCK() CRAYON_MUTEX_UNLOCK(&g_pool_mutex)
#endif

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

static void _free_intcache(TurboState *st) {
    if (st->intcache) {
        for (uint32_t i = 0; i < st->intcache_sz; ++i)
            Py_XDECREF(st->intcache[i]);
        free(st->intcache);
        st->intcache = NULL;
        st->intcache_sz = 0;
    }
}

static int _build_intcache(TurboState *st, uint32_t vsz) {
    _free_intcache(st);
    st->intcache = (PyObject **)malloc((size_t)vsz * sizeof(PyObject *));
    if (!st->intcache) return -1;
    for (uint32_t i = 0; i < vsz; ++i) {
        st->intcache[i] = PyLong_FromLong((long)i);
        if (!st->intcache[i]) {
            for (uint32_t j = 0; j < i; ++j) Py_DECREF(st->intcache[j]);
            free(st->intcache);
            st->intcache = NULL;
            st->intcache_sz = 0;
            return -1;
        }
    }
    st->intcache_sz = vsz;
    return 0;
}

static void state_release(TurboState *st) {
    _free_intcache(st);
    free(st->nodes);
    st->nodes = NULL;
    free(st->root2);
    st->root2 = NULL;
    if (st->pybuf_held) {
        PyBuffer_Release(&st->pybuf);
        st->pybuf_held = 0;
    }
    Py_XDECREF(st->buf_owner);
    st->buf_owner = NULL;
    st->size = 0;
    st->state_id = 0;
}

static void _build_luts(TurboState *st) {
    for (int c = 0; c < 256; ++c) {
        st->isword[c] = ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                         (c >= '0' && c <= '9') || c == '_' || c >= 0x80) ? 1 : 0;
    }
    memset(st->nwc_bit, 0, sizeof(st->nwc_bit));
    for (int c = 0; c < 256; ++c) {
        if (st->isword[c]) {
            st->cross_bit[c] = EXT_WORD_BIT;
            continue;
        }
        uint16_t b;
        switch (c) {
            case ' ':  b = 1u << 0;  break;
            case '\n': b = 1u << 1;  break;
            case '.':  b = 1u << 2;  break;
            case ',':  b = 1u << 3;  break;
            case '-':  b = 1u << 4;  break;
            case '\'': b = 1u << 5;  break;
            case '"':  b = 1u << 6;  break;
            case ':':  b = 1u << 7;  break;
            case '/':  b = 1u << 8;  break;
            case '(':  b = 1u << 9;  break;
            case ')':  b = 1u << 10; break;
            case '=':  b = 1u << 11; break;
            case ';':  b = 1u << 12; break;
            case '[':  b = 1u << 13; break;
            default:   b = 1u << 14; break;
        }
        st->nwc_bit[c] = b;
        st->cross_bit[c] = b;
    }
    memset(st->can_extend, 0, sizeof(st->can_extend));
    memset(st->cross_after_word, 0, sizeof(st->cross_after_word));
    memset(st->pair_bits, 0, sizeof(st->pair_bits));
    st->has_space_prefix = 0;
    st->has_caw = 0;

    DATNode *nodes = st->nodes;
    int32_t root_children[256];
    for (int c = 0; c < 256; ++c) {
        int32_t nx = nodes[0].base + c;
        if (nx > 0 && (uint32_t)nx < st->size && nodes[nx].check == 0) {
            root_children[c] = nx;
            st->byte_lut[c] = (nodes[nx].value != -1) ? nodes[nx].value : -1;
        } else {
            root_children[c] = -1;
            st->byte_lut[c] = -1;
        }
    }

    for (int c0 = 0; c0 < 256; ++c0) {
        int32_t nx1 = root_children[c0];
        if (nx1 > 0) {
            int32_t b1 = nodes[nx1].base;
            for (int c1 = 0; c1 < 256; ++c1) {
                int32_t nx2 = b1 + c1;
                if (nx2 > 0 && (uint32_t)nx2 < st->size && nodes[nx2].check == nx1) {
                    st->can_extend[c0] = 1;
                    if (c0 == ' ' && st->isword[c1]) {
                        st->has_space_prefix = 1;
                        break;
                    }
                    if (c0 != ' ') break;
                }
            }
        }
    }

    for (uint32_t i = 1; i < st->size; ++i) {
        int32_t p = nodes[i].check;
        if (p > 0 && (uint32_t)p < st->size) {
            int32_t c = (int32_t)i - nodes[p].base;
            if ((uint32_t)c < 256u) {
                if (!st->isword[c]) {
                    nodes[p].nwc_mask |= st->nwc_bit[c];
                } else {
                    nodes[p].nwc_mask |= EXT_WORD_BIT;
                }
                int32_t gp = nodes[p].check;
                if (gp >= 0 && (uint32_t)gp < st->size) {
                    int32_t pc = p - nodes[gp].base;
                    if ((uint32_t)pc < 256u) {
                        st->pair_bits[pc][c >> 6] |= (1ULL << (c & 63));
                        if (!st->isword[c] && st->isword[pc]) {
                            st->cross_after_word[c] = 1;
                            st->has_caw = 1;
                        }
                    }
                }
            }
        }
    }

    Root2 *r2 = st->root2;
    for (int c0 = 0; c0 < 256; ++c0) {
        int32_t nx1 = root_children[c0];
        int32_t b1_val = (nx1 > 0) ? nodes[nx1].value : -1;
        uint16_t nwc1 = (nx1 > 0) ? nodes[nx1].nwc_mask : 0;
        int32_t b1_base = (nx1 > 0) ? nodes[nx1].base : 0;
        for (int c1 = 0; c1 < 256; ++c1) {
            Root2 *e = &r2[(c0 << 8) | c1];
            if (nx1 <= 0) {
                e->node = -1;
                e->best = -1;
                e->blen = 0;
                e->best_nwc = 0;
                continue;
            }
            int32_t nx2 = b1_base + c1;
            if (nx2 > 0 && (uint32_t)nx2 < st->size && nodes[nx2].check == nx1) {
                e->node = nx2;
                if (nodes[nx2].value != -1) {
                    e->best = nodes[nx2].value;
                    e->blen = 2;
                    e->best_nwc = nodes[nx2].nwc_mask;
                } else if (b1_val != -1) {
                    e->best = b1_val;
                    e->blen = 1;
                    e->best_nwc = nwc1;
                } else {
                    e->best = -1;
                    e->blen = 0;
                    e->best_nwc = 0;
                }
            } else {
                e->node = -1;
                e->best = b1_val;
                e->blen = (b1_val != -1) ? 1 : 0;
                e->best_nwc = (b1_val != -1) ? nwc1 : 0;
            }
        }
    }

    for (int c = 0; c < 256; ++c) {
        if (!st->isword[c] && !st->can_extend[c]) {
            st->fast_sep_lut[c] = (st->byte_lut[c] >= 0) ? st->byte_lut[c] : st->unk_id;
        } else {
            st->fast_sep_lut[c] = -1;
        }
    }
}

static inline uint32_t hash16_fast(uint64_t v0, uint64_t v1, size_t wl) {
#if HAVE_X86 && defined(__SSE4_2__)
    uint64_t h0 = __builtin_ia32_crc32di((uint64_t)wl, v0);
    if (UNLIKELY(v1 != 0)) {
        h0 = __builtin_ia32_crc32di(h0, v1);
    }
    return (uint32_t)h0;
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

static inline uint64_t _wc_mask64(const uint8_t *p) {
    uint64_t lo = (uint64_t)_wc_mask32(p);
    uint64_t hi = (uint64_t)_wc_mask32(p + 32);
    return lo | (hi << 32);
}

static size_t find_nonword(const uint8_t *t, size_t p, size_t n, const uint8_t *iw) {
    while (p + 32 <= n) {
        uint32_t b = _wc_mask32(t + p);
        if (b != 0xFFFFFFFFu) return p + (size_t)crayon_ctz32(~b);
        p += 32;
    }
    for (; p < n; ++p) { if (!iw[t[p]]) break; }
    return p;
}

static size_t find_word(const uint8_t *t, size_t p, size_t n, const uint8_t *iw) {
    while (p + 32 <= n) {
        uint32_t b = _wc_mask32(t + p);
        if (b != 0) return p + (size_t)crayon_ctz32(b);
        p += 32;
    }
    for (; p < n; ++p) { if (iw[t[p]]) break; }
    return p;
}
#else
static size_t find_nonword(const uint8_t *t, size_t p, size_t n, const uint8_t *iw) {
    for (; p < n; ++p) { if (!iw[t[p]]) break; }
    return p;
}

static size_t find_word(const uint8_t *t, size_t p, size_t n, const uint8_t *iw) {
    for (; p < n; ++p) { if (iw[t[p]]) break; }
    return p;
}
#endif

static inline int dat_match(const TurboState * restrict st, const uint8_t * restrict t,
                            size_t end, size_t pos, int32_t * restrict out,
                            uint16_t * restrict out_nwc) {
    const DATNode * restrict nodes = st->nodes;
    uint32_t sz = st->size;
    int32_t best = -1;
    int blen = 0;
    uint16_t best_nwc = 0;

    if (LIKELY(pos + 1 < end)) {
        const Root2 *r2 = &st->root2[((uint32_t)t[pos] << 8) | t[pos + 1]];
        best = r2->best;
        blen = r2->blen;
        best_nwc = r2->best_nwc;
        int32_t node = r2->node;
        if (node > 0) {
            const DATNode *nd = &nodes[node];
            for (size_t i = pos + 2; i < end; ++i) {
                int32_t nx = nd->base + t[i];
                if (UNLIKELY(nx <= 0 || (uint32_t)nx >= sz || nodes[nx].check != node)) break;
                node = nx;
                nd = &nodes[node];
                if (nd->value != -1) {
                    best = nd->value;
                    blen = (int)(i - pos) + 1;
                    best_nwc = nd->nwc_mask;
                }
            }
        }
    } else if (pos < end) {
        int32_t nx = nodes[0].base + t[pos];
        if (nx > 0 && (uint32_t)nx < sz && nodes[nx].check == 0 && nodes[nx].value != -1) {
            best = nodes[nx].value;
            blen = 1;
            best_nwc = nodes[nx].nwc_mask;
        }
    }
    *out = best;
    if (out_nwc) *out_nwc = best_nwc;
    return blen;
}

typedef struct {
    _Alignas(64) L1Entry l1[L1_TOTAL];
    WCEntry     *l2;
    PhraseEntry *phrase;
    TBuf         out;
    uint64_t     state_id;
} WorkerCache;

static WorkerCache *g_wcache[MAX_WORKERS + 1];

static WorkerCache *_get_worker_cache(int idx) {
    WorkerCache *wc = g_wcache[idx];
    if (UNLIKELY(!wc)) {
        wc = (WorkerCache *)crayon_aligned_alloc(64, sizeof(WorkerCache));
        if (!wc) return NULL;
        memset(wc, 0, sizeof(WorkerCache));
        wc->l2 = (WCEntry *)crayon_aligned_alloc(64, L2_TOTAL * sizeof(WCEntry));
        wc->phrase = (PhraseEntry *)crayon_aligned_alloc(64, PHRASE_TOTAL * sizeof(PhraseEntry));
        if (!wc->l2 || !wc->phrase) {
            crayon_aligned_free(wc->l2);
            crayon_aligned_free(wc->phrase);
            crayon_aligned_free(wc);
            return NULL;
        }
        memset(wc->l2, 0, L2_TOTAL * sizeof(WCEntry));
        memset(wc->phrase, 0, PHRASE_TOTAL * sizeof(PhraseEntry));
        g_wcache[idx] = wc;
    }
    return wc;
}

static inline uint32_t hash_phrase16(const uint8_t *p) {
    uint64_t a, b;
    memcpy(&a, p, 8);
    memcpy(&b, p + 8, 8);
#if HAVE_X86 && defined(__SSE4_2__)
    uint64_t h = __builtin_ia32_crc32di(0x9e3779b97f4a7c15ULL, a);
    h = __builtin_ia32_crc32di(h, b);
    return (uint32_t)(h ^ (h >> 16));
#else
    uint64_t h = (a * 11400714819323198485ULL) ^ (b * 14029467366897019727ULL);
    return (uint32_t)(h ^ (h >> 32));
#endif
}

FORCE_INLINE size_t tokenize_core(const TurboState * restrict st, const uint8_t * restrict text,
                                  size_t len, int32_t * restrict dst, WorkerCache * restrict wcache,
                                  const int space_prefix, const int has_caw) {
    if (UNLIKELY(wcache->state_id != st->state_id)) {
        memset(wcache->l1, 0, sizeof(wcache->l1));
        memset(wcache->l2, 0, L2_TOTAL * sizeof(WCEntry));
        memset(wcache->phrase, 0, PHRASE_TOTAL * sizeof(PhraseEntry));
        wcache->state_id = st->state_id;
    }

    L1Entry * restrict l1 = wcache->l1;
    WCEntry * restrict l2 = wcache->l2;
    PhraseEntry * restrict pcache = wcache->phrase;
    const int32_t * restrict blut = st->byte_lut;
    const int32_t * restrict fsep = st->fast_sep_lut;
    const uint8_t * restrict isw_lut = st->isword;
    const uint8_t * restrict ce = st->can_extend;
    const uint16_t * restrict nwc_bit = st->nwc_bit;
    const uint16_t * restrict cross_bit = st->cross_bit;
    const int32_t unk = st->unk_id;

    int32_t * restrict op = dst;
    size_t pos = 0;
    size_t phrase_pos = 0;
    int32_t *phrase_op = dst;
    size_t phrase_prev_pos = 0;
    int32_t *phrase_prev_op = dst;
    uint16_t phrase_prev_nwc = 0xFFFFu;
    int phrase_active = 0;

#if HAVE_AVX2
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
            size_t _tz = (size_t)crayon_ctz64(_inv); \
            if (LIKELY(_off + _tz < 64)) { \
                (out_we) = _sp + _tz; \
            } else { \
                (out_we) = find_nonword(text, blk_end, len, isw_lut); \
            } \
        } else { \
            (out_we) = find_nonword(text, blk_end, len, isw_lut); \
        } \
    } else { \
        (out_we) = find_nonword(text, _sp, len, isw_lut); \
    } \
} while (0)

#define CAW_FALLBACK(ws_val, we_val) do { \
    size_t _wp = (ws_val); \
    while (_wp < (we_val)) { \
        int32_t _tid; \
        int _ml = dat_match(st, text, len, _wp, &_tid, NULL); \
        if (_ml > 0) { *op++ = _tid; _wp += (size_t)_ml; } \
        else         { *op++ = unk;  _wp++; } \
    } \
    pos = _wp; \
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
            if (has_caw && UNLIKELY(_we < len && (_l1e->nwc_mask & nwc_bit[text[_we]]))) { \
                CAW_FALLBACK(_ws, _we); \
                break; \
            } \
            uint8_t _nt = _l1e->ntoks; \
            if (LIKELY(_nt == 1)) { \
                *op++ = _l1e->ids[0]; \
            } else { \
                *op++ = _l1e->ids[0]; \
                *op++ = _l1e->ids[1]; \
                if (_nt == 3) *op++ = _l1e->ids[2]; \
            } \
            pos = _we; \
            seg_nwc = _l1e->nwc_mask; \
            break; \
        } \
        uint64_t _key = ((uint64_t)_h) | ((uint64_t)_wl << 56) | (((_v0 ^ _v1) & 0xFFFFFFULL) << 32); \
        uint32_t _si = (_h ^ (_h >> 15)) & L2_SET_MASK; \
        WCEntry *_e0 = &l2[_si * 2], *_e1 = _e0 + 1; \
        if (LIKELY(_e0->key == _key && _e0->ntoks > 0)) { \
            if (has_caw && UNLIKELY(_we < len && (_e0->nwc_mask & nwc_bit[text[_we]]))) { \
                CAW_FALLBACK(_ws, _we); \
                break; \
            } \
            int _nt = _e0->ntoks; \
            *op++ = _e0->ids[0]; \
            if (_nt >= 2) *op++ = _e0->ids[1]; \
            if (_nt >= 3) *op++ = _e0->ids[2]; \
            if (_nt == 4) *op++ = _e0->ids[3]; \
            if (_nt <= 3) { \
                _l1e->v0 = _v0; _l1e->v1 = _v1; _l1e->wlen = (uint8_t)_wl; \
                _l1e->ntoks = (uint8_t)_nt; _l1e->nwc_mask = (uint16_t)_e0->nwc_mask; \
                _l1e->ids[0] = _e0->ids[0]; _l1e->ids[1] = _e0->ids[1]; _l1e->ids[2] = _e0->ids[2]; \
            } \
            pos = _we; \
            seg_nwc = (uint16_t)_e0->nwc_mask; \
            break; \
        } \
        if (UNLIKELY(_e1->key == _key && _e1->ntoks > 0)) { \
            WCEntry _tmp = *_e0; *_e0 = *_e1; *_e1 = _tmp; \
            if (has_caw && UNLIKELY(_we < len && (_e0->nwc_mask & nwc_bit[text[_we]]))) { \
                CAW_FALLBACK(_ws, _we); \
                break; \
            } \
            int _nt = _e0->ntoks; \
            *op++ = _e0->ids[0]; \
            if (_nt >= 2) *op++ = _e0->ids[1]; \
            if (_nt >= 3) *op++ = _e0->ids[2]; \
            if (_nt == 4) *op++ = _e0->ids[3]; \
            if (_nt <= 3) { \
                _l1e->v0 = _v0; _l1e->v1 = _v1; _l1e->wlen = (uint8_t)_wl; \
                _l1e->ntoks = (uint8_t)_nt; _l1e->nwc_mask = (uint16_t)_e0->nwc_mask; \
                _l1e->ids[0] = _e0->ids[0]; _l1e->ids[1] = _e0->ids[1]; _l1e->ids[2] = _e0->ids[2]; \
            } \
            pos = _we; \
            seg_nwc = (uint16_t)_e0->nwc_mask; \
            break; \
        } \
        size_t _wp = _ws; \
        int32_t _ts[4] = {-1, -1, -1, -1}; \
        int _cnt = 0; \
        uint16_t _last_nwc = 0xFFFFu; \
        int32_t *_op_save = op; \
        while (_wp < _we) { \
            int32_t _tid; \
            int _ml = dat_match(st, text, _we, _wp, &_tid, &_last_nwc); \
            if (_ml > 0) { *op++ = _tid; if (_cnt < 4) _ts[_cnt] = _tid; _cnt++; _wp += (size_t)_ml; } \
            else         { *op++ = unk;  if (_cnt < 4) _ts[_cnt] = unk;  _cnt++; _wp++; _last_nwc = 0xFFFFu; } \
        } \
        *_e1 = *_e0; \
        _e0->key = _key; \
        _e0->nwc_mask = _last_nwc; \
        if (_cnt >= 1 && _cnt <= 4) { \
            _e0->ntoks = _cnt; \
            _e0->ids[0] = _ts[0]; _e0->ids[1] = _ts[1]; _e0->ids[2] = _ts[2]; _e0->ids[3] = _ts[3]; \
            if (_cnt <= 3) { \
                _l1e->v0 = _v0; _l1e->v1 = _v1; _l1e->wlen = (uint8_t)_wl; \
                _l1e->ntoks = (uint8_t)_cnt; _l1e->nwc_mask = _last_nwc; \
                _l1e->ids[0] = _ts[0]; _l1e->ids[1] = _ts[1]; _l1e->ids[2] = _ts[2]; \
            } \
        } else { \
            _e0->ntoks = 0; \
        } \
        if (has_caw && UNLIKELY(_we < len && (_last_nwc & nwc_bit[text[_we]]))) { \
            op = _op_save; \
            CAW_FALLBACK(_ws, _we); \
            break; \
        } \
        pos = _we; \
        seg_nwc = _last_nwc; \
    } else if (_wl <= MAX_WORD_LEN) { \
        uint64_t _key = word_key(text + _ws, _wl); \
        uint32_t _si = (uint32_t)((_key * 11400714819323198485ULL) >> 48) & L2_SET_MASK; \
        WCEntry *_e0 = &l2[_si * 2], *_e1 = _e0 + 1; \
        if (LIKELY(_e0->key == _key && _e0->ntoks > 0)) { \
            if (has_caw && UNLIKELY(_we < len && (_e0->nwc_mask & nwc_bit[text[_we]]))) { \
                CAW_FALLBACK(_ws, _we); \
                break; \
            } \
            int _nt = _e0->ntoks; \
            for (int _k = 0; _k < _nt; ++_k) *op++ = _e0->ids[_k]; \
            pos = _we; \
            seg_nwc = (uint16_t)_e0->nwc_mask; \
            break; \
        } \
        if (UNLIKELY(_e1->key == _key && _e1->ntoks > 0)) { \
            WCEntry _tmp = *_e0; *_e0 = *_e1; *_e1 = _tmp; \
            if (has_caw && UNLIKELY(_we < len && (_e0->nwc_mask & nwc_bit[text[_we]]))) { \
                CAW_FALLBACK(_ws, _we); \
                break; \
            } \
            int _nt = _e0->ntoks; \
            for (int _k = 0; _k < _nt; ++_k) *op++ = _e0->ids[_k]; \
            pos = _we; \
            seg_nwc = (uint16_t)_e0->nwc_mask; \
            break; \
        } \
        size_t _wp = _ws; \
        int32_t _ts[4] = {-1, -1, -1, -1}; \
        int _cnt = 0; \
        uint16_t _last_nwc = 0xFFFFu; \
        int32_t *_op_save = op; \
        while (_wp < _we) { \
            int32_t _tid; \
            int _ml = dat_match(st, text, _we, _wp, &_tid, &_last_nwc); \
            if (_ml > 0) { *op++ = _tid; if (_cnt < 4) _ts[_cnt] = _tid; _cnt++; _wp += (size_t)_ml; } \
            else         { *op++ = unk;  if (_cnt < 4) _ts[_cnt] = unk;  _cnt++; _wp++; _last_nwc = 0xFFFFu; } \
        } \
        *_e1 = *_e0; \
        _e0->key = _key; \
        _e0->nwc_mask = _last_nwc; \
        _e0->ntoks = (_cnt >= 1 && _cnt <= 4) ? _cnt : 0; \
        _e0->ids[0] = _ts[0]; _e0->ids[1] = _ts[1]; _e0->ids[2] = _ts[2]; _e0->ids[3] = _ts[3]; \
        if (has_caw && UNLIKELY(_we < len && (_last_nwc & nwc_bit[text[_we]]))) { \
            op = _op_save; \
            CAW_FALLBACK(_ws, _we); \
            break; \
        } \
        pos = _we; \
        seg_nwc = _last_nwc; \
    } else { \
        CAW_FALLBACK(_ws, _we); \
    } \
} while (0)

    while (pos < len) {
        uint8_t c0 = text[pos];
#if HAVE_AVX2
        if (!phrase_active && (len <= 131072 || c0 == '\n' || c0 == '"') && LIKELY(pos + 32 <= len)) {
        probe_phrase:;
            if (LIKELY(pos + 32 <= len)) {
                uint32_t ph = hash_phrase16(text + pos) & PHRASE_MASK;
                PhraseEntry * restrict pe0 = &pcache[ph * 2];
                PhraseEntry * restrict pe1 = pe0 + 1;
                __m256i tv = _mm256_loadu_si256((const __m256i *)(text + pos));
                if (LIKELY(pe0->ntoks > 0)) {
                    __m256i pv = _mm256_load_si256((const __m256i *)pe0->bytes);
                    uint32_t eq = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(tv, pv));
                    if (LIKELY(((~eq) & pe0->len_mask) == 0)) {
                        size_t npos = pos + pe0->clen;
                        if (LIKELY(npos == len || !(pe0->last_nwc & cross_bit[text[npos]]))) {
                            __m256i id0 = _mm256_load_si256((const __m256i *)pe0->ids);
                            _mm256_storeu_si256((__m256i *)op, id0);
                            op += pe0->ntoks;
                            pos = npos;
                            goto probe_phrase;
                        }
                    }
                }
                if (UNLIKELY(pe1->ntoks > 0)) {
                    __m256i pv = _mm256_load_si256((const __m256i *)pe1->bytes);
                    uint32_t eq = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(tv, pv));
                    if (LIKELY(((~eq) & pe1->len_mask) == 0)) {
                        size_t npos = pos + pe1->clen;
                        if (LIKELY(npos == len || !(pe1->last_nwc & cross_bit[text[npos]]))) {
                            PhraseEntry tmp = *pe0; *pe0 = *pe1; *pe1 = tmp;
                            __m256i id0 = _mm256_load_si256((const __m256i *)pe0->ids);
                            _mm256_storeu_si256((__m256i *)op, id0);
                            op += pe0->ntoks;
                            pos = npos;
                            goto probe_phrase;
                        }
                    }
                }
                phrase_active = 1;
                phrase_pos = pos;
                phrase_op = op;
                phrase_prev_pos = pos;
                phrase_prev_op = op;
                phrase_prev_nwc = 0xFFFFu;
                c0 = text[pos];
            }
        }
#endif
        uint16_t seg_nwc = 0xFFFFu;

        if (space_prefix && LIKELY(c0 == ' ' && pos + 1 < len && isw_lut[text[pos + 1]])) {
            size_t ws = pos;
            size_t we;
#if HAVE_AVX2
            NEXT_WORD_END(ws + 2, we);
#else
            we = find_nonword(text, ws + 2, len, isw_lut);
#endif
            do {
                WORD_LOOKUP_AND_EMIT(ws, we);
            } while (0);
        } else if (isw_lut[c0]) {
            size_t ws = pos;
            size_t we;
#if HAVE_AVX2
            NEXT_WORD_END(ws + 1, we);
#else
            we = find_nonword(text, ws + 1, len, isw_lut);
#endif
            do {
                WORD_LOOKUP_AND_EMIT(ws, we);
            } while (0);

            if (!space_prefix) {
                int32_t sep;
                while (LIKELY(pos < len) && (sep = fsep[text[pos]]) >= 0) {
                    *op++ = sep;
                    pos++;
                    seg_nwc = 0;
                }
            }
        } else {
            int32_t sep0 = fsep[c0];
            if (sep0 >= 0) {
                *op++ = sep0;
                pos++;
                seg_nwc = 0;
                int32_t sep;
                while (LIKELY(pos < len) && (sep = fsep[text[pos]]) >= 0) {
                    *op++ = sep;
                    pos++;
                }
            } else {
                size_t ne = find_word(text, pos, len, isw_lut);
                if (space_prefix && ne > pos && text[ne - 1] == ' ' && ne < len && isw_lut[text[ne]]) {
                    ne--;
                }
                size_t nwl = ne - pos;
                if (nwl >= 2 && nwl <= 16 && pos + 16 <= len &&
                    (ne == len || !(st->pair_bits[text[ne - 1]][text[ne] >> 6] & (1ULL << (text[ne] & 63))))) {
                    uint64_t _v0, _v1;
                    memcpy(&_v0, text + pos, 8);
                    memcpy(&_v1, text + pos + 8, 8);
                    _v0 &= M16[nwl][0];
                    _v1 &= M16[nwl][1];
                    uint32_t _h = hash16_fast(_v0, _v1, nwl);
                    L1Entry * restrict _l1e = &l1[_h & L1_SET_MASK];
                    if (LIKELY(_l1e->v0 == _v0 && _l1e->v1 == _v1 && _l1e->wlen == (uint8_t)nwl)) {
                        uint8_t _nt = _l1e->ntoks;
                        *op++ = _l1e->ids[0];
                        if (_nt >= 2) *op++ = _l1e->ids[1];
                        if (_nt == 3) *op++ = _l1e->ids[2];
                        seg_nwc = _l1e->nwc_mask;
                        pos = ne;
                        goto nw_done;
                    }
                    uint64_t _key = ((uint64_t)_h) | ((uint64_t)nwl << 56) | (((_v0 ^ _v1) & 0xFFFFFFULL) << 32);
                    uint32_t _si = (_h ^ (_h >> 15)) & L2_SET_MASK;
                    WCEntry *_e0 = &l2[_si * 2], *_e1 = _e0 + 1;
                    if (LIKELY(_e0->key == _key && _e0->ntoks > 0)) {
                        int _nt = _e0->ntoks;
                        *op++ = _e0->ids[0];
                        if (_nt >= 2) *op++ = _e0->ids[1];
                        if (_nt >= 3) *op++ = _e0->ids[2];
                        if (_nt == 4) *op++ = _e0->ids[3];
                        if (_nt <= 3) {
                            _l1e->v0 = _v0; _l1e->v1 = _v1; _l1e->wlen = (uint8_t)nwl;
                            _l1e->ntoks = (uint8_t)_nt; _l1e->nwc_mask = (uint16_t)_e0->nwc_mask;
                            _l1e->ids[0] = _e0->ids[0]; _l1e->ids[1] = _e0->ids[1]; _l1e->ids[2] = _e0->ids[2];
                        }
                        seg_nwc = (uint16_t)_e0->nwc_mask;
                        pos = ne;
                        goto nw_done;
                    }
                    size_t wp = pos;
                    int32_t _ts[4] = {-1, -1, -1, -1};
                    int _cnt = 0;
                    uint16_t _lnwc = 0xFFFFu;
                    while (wp < ne) {
                        uint8_t cx = text[wp];
                        if (!ce[cx]) {
                            int32_t lt = blut[cx];
                            int32_t t = (lt >= 0) ? lt : unk;
                            *op++ = t;
                            if (_cnt < 4) _ts[_cnt] = t;
                            _cnt++;
                            wp++;
                            _lnwc = 0;
                        } else {
                            int32_t tid;
                            int ml = dat_match(st, text, ne, wp, &tid, &_lnwc);
                            if (ml > 0) { *op++ = tid; if (_cnt < 4) _ts[_cnt] = tid; _cnt++; wp += (size_t)ml; }
                            else        { *op++ = unk; if (_cnt < 4) _ts[_cnt] = unk; _cnt++; wp++; _lnwc = 0xFFFFu; }
                        }
                    }
                    *_e1 = *_e0;
                    _e0->key = _key;
                    _e0->nwc_mask = _lnwc;
                    if (_cnt >= 1 && _cnt <= 4) {
                        _e0->ntoks = _cnt;
                        _e0->ids[0] = _ts[0]; _e0->ids[1] = _ts[1]; _e0->ids[2] = _ts[2]; _e0->ids[3] = _ts[3];
                        if (_cnt <= 3) {
                            _l1e->v0 = _v0; _l1e->v1 = _v1; _l1e->wlen = (uint8_t)nwl;
                            _l1e->ntoks = (uint8_t)_cnt; _l1e->nwc_mask = _lnwc;
                            _l1e->ids[0] = _ts[0]; _l1e->ids[1] = _ts[1]; _l1e->ids[2] = _ts[2];
                        }
                    } else {
                        _e0->ntoks = 0;
                    }
                    seg_nwc = _lnwc;
                    pos = wp;
                } else {
                    size_t wp = pos;
                    while (wp < ne) {
                        uint8_t cx = text[wp];
                        if (!ce[cx]) {
                            int32_t lt = blut[cx];
                            *op++ = (lt >= 0) ? lt : unk;
                            wp++;
                            seg_nwc = 0;
                        } else {
                            int32_t tid;
                            int ml = dat_match(st, text, len, wp, &tid, &seg_nwc);
                            if (ml > 0) { *op++ = tid; wp += (size_t)ml; }
                            else        { *op++ = unk; wp++; seg_nwc = 0xFFFFu; }
                        }
                    }
                    pos = wp;
                }
            nw_done:;
            }
        }
#if HAVE_AVX2
        if (phrase_active) {
            size_t plen = pos - phrase_pos;
            size_t ptoks = (size_t)(op - phrase_op);
            if (plen <= PHRASE_MAX_LEN && ptoks <= PHRASE_MAX_TOKS) {
                phrase_prev_pos = pos;
                phrase_prev_op = op;
                phrase_prev_nwc = seg_nwc;
            } else {
                size_t c_len = phrase_prev_pos - phrase_pos;
                size_t c_toks = (size_t)(phrase_prev_op - phrase_op);
                if (c_len >= 4 && c_toks >= 2 && phrase_pos + 32 <= len) {
                    uint32_t ph = hash_phrase16(text + phrase_pos) & PHRASE_MASK;
                    PhraseEntry * restrict pe0 = &pcache[ph * 2];
                    PhraseEntry * restrict pe1 = pe0 + 1;
                    *pe1 = *pe0;
                    memcpy(pe0->bytes, text + phrase_pos, 24);
                    memcpy(pe0->ids, phrase_op, c_toks * sizeof(int32_t));
                    pe0->len_mask = (1u << c_len) - 1u;
                    pe0->clen = (uint8_t)c_len;
                    pe0->ntoks = (uint8_t)c_toks;
                    pe0->last_nwc = phrase_prev_nwc;
                }
                phrase_active = 0;
            }
        }
#endif
    }

#undef WORD_LOOKUP_AND_EMIT
#undef CAW_FALLBACK
#undef NEXT_WORD_END

    return (size_t)(op - dst);
}

static size_t tokenize_one(const TurboState * restrict st, const uint8_t * restrict text,
                           size_t len, int32_t * restrict dst, WorkerCache * restrict wcache) {
    if (st->has_space_prefix) {
        if (UNLIKELY(st->has_caw)) return tokenize_core(st, text, len, dst, wcache, 1, 1);
        else                       return tokenize_core(st, text, len, dst, wcache, 1, 0);
    } else {
        if (UNLIKELY(st->has_caw)) return tokenize_core(st, text, len, dst, wcache, 0, 1);
        else                       return tokenize_core(st, text, len, dst, wcache, 0, 0);
    }
}

static PyObject *ids_to_pylist(const TurboState *st, const int32_t *ids, Py_ssize_t n) {
    PyObject *lst = PyList_New(n);
    if (!lst) return NULL;
    uint32_t csz = st->intcache_sz;
    PyObject **ic = st->intcache;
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
    CrayonSem      sem_wake;
} WorkerTask;

static int               g_num_workers = 0;
static CrayonThread      g_worker_tids[MAX_WORKERS];
static WorkerTask        g_tasks[MAX_WORKERS + 1];
static const TurboState *g_active_state = NULL;

static const char      **g_batch_txts = NULL;
static Py_ssize_t       *g_batch_lens = NULL;
static size_t           *g_batch_offs = NULL;
static size_t           *g_batch_cnts = NULL;
static int32_t          *g_batch_slab = NULL;
static Py_ssize_t        g_batch_n    = 0;
static atomic_size_t     g_batch_cur  = 0;

static int               g_pool_started = 0;

static void _exec_worker_job(int wid, int kind) {
    WorkerCache *wc = _get_worker_cache(wid);
    const TurboState *st = g_active_state;
    if (kind == JOB_SPLIT_TOK) {
        WorkerTask *t = &g_tasks[wid];
        if (t->len > 0 && wc && st) {
            wc->out.n = 0;
            if (tb_ensure(&wc->out, t->len + 32) == 0) {
                wc->out.n = tokenize_one(st, t->text, t->len, wc->out.d, wc);
            }
        } else if (wc) {
            wc->out.n = 0;
        }
    } else if (kind == JOB_PARALLEL_COPY) {
        WorkerTask *t = &g_tasks[wid];
        if (wc && wc->out.n > 0 && t->copy_dst) {
            memcpy(t->copy_dst + t->out_offset, wc->out.d, wc->out.n * sizeof(int32_t));
        }
    } else if (kind == JOB_BATCH_TOK && wc && st) {
        const size_t chunk = 8;
        for (;;) {
            size_t start = atomic_fetch_add_explicit(&g_batch_cur, chunk, memory_order_relaxed);
            if (start >= (size_t)g_batch_n) break;
            size_t end = start + chunk;
            if (end > (size_t)g_batch_n) end = (size_t)g_batch_n;
            for (size_t idx = start; idx < end; ++idx) {
                size_t blen = (size_t)g_batch_lens[idx];
                g_batch_cnts[idx] = blen
                    ? tokenize_one(st, (const uint8_t *)g_batch_txts[idx], blen,
                                   g_batch_slab + g_batch_offs[idx], wc)
                    : 0;
            }
        }
    }
}

#ifdef _WIN32
static DWORD WINAPI _pool_thread_win(LPVOID arg);
#endif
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
            crayon_sem_wait(&t->sem_wake);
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
    if (g_pool_started) {
        for (int i = 1; i <= g_num_workers; ++i) {
            WorkerTask *t = &g_tasks[i];
            uint32_t next_gen = atomic_load_explicit(&t->req_gen, memory_order_relaxed) + 1;
            t->kind = JOB_SHUTDOWN;
            atomic_store_explicit(&t->req_gen, next_gen, memory_order_seq_cst);
            crayon_sem_post(&t->sem_wake);
        }
        for (int i = 0; i < g_num_workers; ++i) {
            #ifdef _WIN32
            WaitForSingleObject(g_worker_tids[i], INFINITE);
            CloseHandle(g_worker_tids[i]);
#else
            pthread_join(g_worker_tids[i], NULL);
#endif
            crayon_sem_destroy(&g_tasks[i + 1].sem_wake);
        }
        g_pool_started = 0;
        g_num_workers = 0;
        for (int i = 0; i <= MAX_WORKERS; ++i) {
            if (g_wcache[i]) {
                tb_free(&g_wcache[i]->out);
                crayon_aligned_free(g_wcache[i]->l2);
                crayon_aligned_free(g_wcache[i]->phrase);
                crayon_aligned_free(g_wcache[i]);
                g_wcache[i] = NULL;
            }
        }
    }
    _free_intcache(&g_default_state);
    free(g_default_state.nodes);
    g_default_state.nodes = NULL;
    free(g_default_state.root2);
    g_default_state.root2 = NULL;
    g_default_state.buf_owner = NULL;
    g_default_state.pybuf_held = 0;
    g_default_state.size = 0;
}

#ifdef _WIN32
static DWORD WINAPI _pool_thread_win(LPVOID arg) { _pool_thread_fn(arg); return 0; }
#endif
static int _detect_available_cpus(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors > 1) ? (int)si.dwNumberOfProcessors : 1;
#else
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        int c = CPU_COUNT(&set);
        if (c >= 1) return c;
    }
#endif
    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    return (nprocs > 1) ? (int)nprocs : 1;
#endif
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
        crayon_sem_init(&t->sem_wake);
        #ifdef _WIN32
        g_worker_tids[g_num_workers] = CreateThread(NULL, 0, _pool_thread_win, (LPVOID)(intptr_t)i, 0, NULL);
        if (g_worker_tids[g_num_workers] == NULL) {
#else
        if (pthread_create(&g_worker_tids[g_num_workers], NULL, _pool_thread_fn, (void *)(intptr_t)i) != 0) {
#endif
            crayon_sem_destroy(&t->sem_wake);
            break;
        }
        g_num_workers++;
    }
    g_pool_started = 1;
}

static void _dispatch_pool(int kind, int n_workers) {
    for (int i = 1; i <= n_workers; ++i) {
        WorkerTask *t = &g_tasks[i];
        uint32_t next_gen = atomic_load_explicit(&t->req_gen, memory_order_relaxed) + 1;
        t->kind = kind;
        atomic_store_explicit(&t->req_gen, next_gen, memory_order_seq_cst);
        if (atomic_load_explicit(&t->sleeping, memory_order_seq_cst)) {
            crayon_sem_post(&t->sem_wake);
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

static inline int _pair_in_dat(const TurboState *st, uint8_t a, uint8_t b) {
    return (int)((st->pair_bits[a][b >> 6] >> (b & 63)) & 1ULL);
}

/* A boundary p is exact iff (t[p-1], t[p]) never appears inside any DAT token. */
static size_t split_safe(const TurboState *st, const uint8_t *t, size_t lo_bound,
                         size_t target, size_t hi_bound) {
    if (target >= hi_bound) return hi_bound;
    size_t min_p = (lo_bound > 0) ? lo_bound : 1;
    size_t search_lo = (target > 4096 && target - 4096 > min_p) ? (target - 4096) : min_p;

    for (size_t p = target; p >= search_lo; --p) {
        if ((t[p] == ' ' || t[p - 1] == '\n' || t[p - 1] == '\t') && !_pair_in_dat(st, t[p - 1], t[p])) {
            return p;
        }
    }
    for (size_t p = target; p >= search_lo; --p) {
        if (!_pair_in_dat(st, t[p - 1], t[p])) return p;
    }
    size_t search_hi = (target + 4096 < hi_bound) ? (target + 4096) : (hi_bound - 1);
    for (size_t p = target + 1; p <= search_hi; ++p) {
        if (!_pair_in_dat(st, t[p - 1], t[p])) return p;
    }
    return 0;
}

static int tokenize_parallel(const TurboState *st, const uint8_t *text, size_t len,
                             int *out_threads, size_t *out_total) {
    int max_t = g_num_workers + 1;
    size_t thresh = (max_t <= 2) ? (64 * 1024) : (32 * 1024);
    int n_threads = (len >= thresh) ? (int)(len / MIN_CHUNK_BYTES) : 1;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > max_t) n_threads = max_t;

    if (n_threads == 1) {
        WorkerCache *wc0 = _get_worker_cache(0);
        if (!wc0) return -1;
        if (tb_ensure(&wc0->out, len + 32) != 0) return -1;
        wc0->out.n = tokenize_one(st, text, len, wc0->out.d, wc0);
        *out_threads = 1;
        *out_total = wc0->out.n;
        return 0;
    }

    size_t prev = 0;
    int actual = 0;
    for (int i = 0; i < n_threads; ++i) {
        size_t end;
        if (i == n_threads - 1) {
            end = len;
        } else {
            size_t target = ((size_t)(i + 1) * len) / (size_t)n_threads;
            if (target <= prev) target = prev + 1;
            end = split_safe(st, text, prev + 1, target, len);
            if (end == 0) end = len;
        }
        g_tasks[i].text = text + prev;
        g_tasks[i].len = end - prev;
        prev = end;
        actual = i + 1;
        if (prev >= len) break;
    }

    if (actual == 1) {
        WorkerCache *wc0 = _get_worker_cache(0);
        if (!wc0) return -1;
        if (tb_ensure(&wc0->out, len + 32) != 0) return -1;
        wc0->out.n = tokenize_one(st, text, len, wc0->out.d, wc0);
        *out_threads = 1;
        *out_total = wc0->out.n;
        return 0;
    }

    g_active_state = st;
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

static void _free_capsule(PyObject *cap) {
    void *ptr = PyCapsule_GetPointer(cap, NULL);
    free(ptr);
}

static PyObject *state_load_dat(TurboState *st, PyObject *args) {
    PyObject *buf_obj = NULL;
    int unk_id = 1;
    if (!PyArg_ParseTuple(args, "O|i", &buf_obj, &unk_id)) return NULL;

    state_release(st);

    if (PyObject_GetBuffer(buf_obj, &st->pybuf, PyBUF_SIMPLE) != 0) {
        PyErr_SetString(PyExc_TypeError, "Expected buffer");
        return NULL;
    }
    st->pybuf_held = 1;
    Py_INCREF(buf_obj);
    st->buf_owner = buf_obj;

    const char *raw = (const char *)st->pybuf.buf;
    Py_ssize_t bl = st->pybuf.len;
    if (bl < 12 || memcmp(raw, "CRAY", 4) != 0) {
        state_release(st);
        PyErr_SetString(PyExc_ValueError, "Invalid DAT magic");
        return NULL;
    }
    uint32_t sz = *(const uint32_t *)(raw + 8);
    if ((size_t)bl < 12 + (size_t)sz * 12) {
        state_release(st);
        PyErr_SetString(PyExc_ValueError, "DAT too small");
        return NULL;
    }

    DATNode *nodes = (DATNode *)malloc((size_t)sz * sizeof(DATNode));
    Root2 *root2 = (Root2 *)malloc(65536u * sizeof(Root2));
    if (!nodes || !root2) {
        free(nodes);
        free(root2);
        state_release(st);
        return PyErr_NoMemory();
    }

    const char *arr = raw + 12;
    size_t ab = (size_t)sz * 4;
    const int32_t *base   = (const int32_t *)(arr);
    const int32_t *check  = (const int32_t *)(arr + ab);
    const int32_t *values = (const int32_t *)(arr + 2 * ab);

    int32_t maxv = 0;
    for (uint32_t i = 0; i < sz; ++i) {
        nodes[i].base = base[i];
        nodes[i].check = check[i];
        nodes[i].value = values[i];
        nodes[i].nwc_mask = 0;
        nodes[i]._pad = 0;
        if (values[i] > maxv) maxv = values[i];
    }

    st->nodes = nodes;
    st->root2 = root2;
    st->size = sz;
    st->unk_id = unk_id;

    _build_luts(st);

    if (_build_intcache(st, (uint32_t)(maxv + 2)) != 0) {
        state_release(st);
        return PyErr_NoMemory();
    }

    st->state_id = atomic_fetch_add_explicit(&g_next_state_id, 1, memory_order_acq_rel);
    _start_pool();
    return PyLong_FromUnsignedLong(sz);
}

static PyObject *state_tokenize(TurboState *st, PyObject *arg) {
    if (UNLIKELY(!PyUnicode_Check(arg))) {
        PyErr_SetString(PyExc_TypeError, "Expected str");
        return NULL;
    }
    if (UNLIKELY(!st->size)) {
        PyErr_SetString(PyExc_RuntimeError, "call load_dat() first");
        return NULL;
    }
    Py_ssize_t len = 0;
    const char *text = PyUnicode_AsUTF8AndSize(arg, &len);
    if (UNLIKELY(!text)) return NULL;

    if (len <= (Py_ssize_t)STACK_TOK_CAP) {
        int32_t sbuf[STACK_TOK_CAP + 32];
        size_t total_n = 0;
        Py_BEGIN_ALLOW_THREADS
        POOL_LOCK();
        WorkerCache *wc0 = _get_worker_cache(0);
        if (wc0) total_n = tokenize_one(st, (const uint8_t *)text, (size_t)len, sbuf, wc0);
        POOL_UNLOCK();
        Py_END_ALLOW_THREADS

        npy_intp dims[1] = {(npy_intp)total_n};
        PyObject *arr = PyArray_SimpleNew(1, dims, NPY_INT32);
        if (!arr) return NULL;
        if (total_n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr), sbuf, total_n * sizeof(int32_t));
        return arr;
    }

    int n_threads = 1;
    size_t total_n = 0;
    int rc = 0;
    int32_t *out_buf = NULL;

    Py_BEGIN_ALLOW_THREADS
    POOL_LOCK();
    rc = tokenize_parallel(st, (const uint8_t *)text, (size_t)len, &n_threads, &total_n);
    if (rc == 0 && total_n > 0) {
        out_buf = (int32_t *)malloc(total_n * sizeof(int32_t));
        if (!out_buf) {
            rc = -1;
        } else if (n_threads == 1) {
            memcpy(out_buf, _get_worker_cache(0)->out.d, total_n * sizeof(int32_t));
        } else if (total_n < 524288) {
            for (int i = 0; i < n_threads; ++i) {
                WorkerCache *wc = _get_worker_cache(i);
                if (wc && wc->out.n > 0) {
                    memcpy(out_buf + g_tasks[i].out_offset, wc->out.d, wc->out.n * sizeof(int32_t));
                }
            }
        } else {
            for (int i = 0; i < n_threads; ++i) g_tasks[i].copy_dst = out_buf;
            _dispatch_pool(JOB_PARALLEL_COPY, n_threads - 1);
        }
    }
    POOL_UNLOCK();
    Py_END_ALLOW_THREADS

    if (rc != 0) {
        free(out_buf);
        return PyErr_NoMemory();
    }

    npy_intp dims[1] = {(npy_intp)total_n};
    if (total_n == 0) return PyArray_SimpleNew(1, dims, NPY_INT32);

    PyObject *arr = PyArray_SimpleNewFromData(1, dims, NPY_INT32, out_buf);
    if (!arr) {
        free(out_buf);
        return NULL;
    }
    PyObject *cap = PyCapsule_New(out_buf, NULL, _free_capsule);
    if (!cap) {
        free(out_buf);
        Py_DECREF(arr);
        return NULL;
    }
    if (PyArray_SetBaseObject((PyArrayObject *)arr, cap) < 0) {
        Py_DECREF(cap);
        Py_DECREF(arr);
        return NULL;
    }
    return arr;
}

static PyObject *state_tokenize_to_list(TurboState *st, PyObject *arg) {
    if (UNLIKELY(!PyUnicode_Check(arg))) {
        PyErr_SetString(PyExc_TypeError, "Expected str");
        return NULL;
    }
    if (UNLIKELY(!st->size)) {
        PyErr_SetString(PyExc_RuntimeError, "call load_dat() first");
        return NULL;
    }
    Py_ssize_t len = 0;
    const char *text = PyUnicode_AsUTF8AndSize(arg, &len);
    if (UNLIKELY(!text)) return NULL;

    if (len <= (Py_ssize_t)STACK_TOK_CAP) {
        int32_t sbuf[STACK_TOK_CAP + 32];
        size_t total_n = 0;
        Py_BEGIN_ALLOW_THREADS
        POOL_LOCK();
        WorkerCache *wc0 = _get_worker_cache(0);
        if (wc0) total_n = tokenize_one(st, (const uint8_t *)text, (size_t)len, sbuf, wc0);
        POOL_UNLOCK();
        Py_END_ALLOW_THREADS
        return ids_to_pylist(st, sbuf, (Py_ssize_t)total_n);
    }

    int n_threads = 1;
    size_t total_n = 0;
    int rc = 0;
    int32_t *out_buf = NULL;

    Py_BEGIN_ALLOW_THREADS
    POOL_LOCK();
    rc = tokenize_parallel(st, (const uint8_t *)text, (size_t)len, &n_threads, &total_n);
    if (rc == 0 && total_n > 0) {
        out_buf = (int32_t *)malloc(total_n * sizeof(int32_t));
        if (!out_buf) {
            rc = -1;
        } else if (n_threads == 1) {
            memcpy(out_buf, _get_worker_cache(0)->out.d, total_n * sizeof(int32_t));
        } else {
            for (int i = 0; i < n_threads; ++i) {
                WorkerCache *wc = _get_worker_cache(i);
                if (wc && wc->out.n > 0) {
                    memcpy(out_buf + g_tasks[i].out_offset, wc->out.d, wc->out.n * sizeof(int32_t));
                }
            }
        }
    }
    POOL_UNLOCK();
    Py_END_ALLOW_THREADS

    if (rc != 0) {
        free(out_buf);
        return PyErr_NoMemory();
    }
    PyObject *lst = ids_to_pylist(st, out_buf, (Py_ssize_t)total_n);
    free(out_buf);
    return lst;
}

static PyObject *state_tokenize_batch_impl(TurboState *st, PyObject *sl, int as_list) {
    if (!st->size) { PyErr_SetString(PyExc_RuntimeError, "call load_dat() first"); return NULL; }
    Py_ssize_t n = PyList_GET_SIZE(sl);
    if (!n) return PyList_New(0);

    const char **txts = (const char **)malloc((size_t)n * sizeof(char *));
    Py_ssize_t  *lens = (Py_ssize_t *)malloc((size_t)n * sizeof(Py_ssize_t));
    size_t      *offs = (size_t *)malloc((size_t)n * sizeof(size_t));
    size_t      *cnts = (size_t *)calloc((size_t)n, sizeof(size_t));
    if (!txts || !lens || !offs || !cnts) {
        free(txts); free(lens); free(offs); free(cnts);
        return PyErr_NoMemory();
    }

    size_t slab_ints = 0;
    size_t total_bytes = 0;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *it = PyList_GET_ITEM(sl, i);
        if (!PyUnicode_Check(it)) {
            free(txts); free(lens); free(offs); free(cnts);
            PyErr_Format(PyExc_TypeError, "Item %zd not str", i);
            return NULL;
        }
        txts[i] = PyUnicode_AsUTF8AndSize(it, &lens[i]);
        if (!txts[i]) {
            free(txts); free(lens); free(offs); free(cnts);
            return NULL;
        }
        offs[i] = slab_ints;
        size_t padded = (((size_t)lens[i] + 31u) & ~(size_t)15u);
        slab_ints += padded ? padded : 32u;
        total_bytes += (size_t)lens[i];
    }

    int32_t *slab = (int32_t *)malloc((slab_ints ? slab_ints : 1) * sizeof(int32_t));
    if (!slab) {
        free(txts); free(lens); free(offs); free(cnts);
        return PyErr_NoMemory();
    }

    Py_BEGIN_ALLOW_THREADS
    POOL_LOCK();
    if (g_num_workers > 0 && n > 1 && total_bytes >= 16 * 1024) {
        int nw = (n - 1 < g_num_workers) ? (int)(n - 1) : g_num_workers;
        g_active_state = st;
        g_batch_txts = txts;
        g_batch_lens = lens;
        g_batch_offs = offs;
        g_batch_cnts = cnts;
        g_batch_slab = slab;
        g_batch_n = n;
        atomic_store_explicit(&g_batch_cur, 0, memory_order_release);
        _dispatch_pool(JOB_BATCH_TOK, nw);
    } else {
        WorkerCache *wc0 = _get_worker_cache(0);
        if (wc0) {
            for (Py_ssize_t i = 0; i < n; ++i) {
                size_t blen = (size_t)lens[i];
                cnts[i] = blen
                    ? tokenize_one(st, (const uint8_t *)txts[i], blen, slab + offs[i], wc0)
                    : 0;
            }
        }
    }
    POOL_UNLOCK();
    Py_END_ALLOW_THREADS

    PyObject *res = PyList_New(n);
    if (!res) {
        free(slab); free(txts); free(lens); free(offs); free(cnts);
        return NULL;
    }
    PyObject *cap = NULL;
    if (!as_list) {
        cap = PyCapsule_New(slab, NULL, _free_capsule);
        if (!cap) {
            free(slab); free(txts); free(lens); free(offs); free(cnts);
            Py_DECREF(res);
            return NULL;
        }
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *sub;
        const int32_t *src = slab + offs[i];
        size_t cnt = cnts[i];
        if (as_list) {
            sub = ids_to_pylist(st, src, (Py_ssize_t)cnt);
        } else {
            npy_intp dims[1] = {(npy_intp)cnt};
            sub = PyArray_SimpleNewFromData(1, dims, NPY_INT32, (void *)src);
            if (sub) {
                Py_INCREF(cap);
                if (PyArray_SetBaseObject((PyArrayObject *)sub, cap) < 0) {
                    Py_DECREF(sub);
                    sub = NULL;
                }
            }
        }
        if (!sub) {
            Py_DECREF(res);
            if (as_list) free(slab);
            else Py_DECREF(cap);
            free(txts); free(lens); free(offs); free(cnts);
            return NULL;
        }
        PyList_SET_ITEM(res, i, sub);
    }
    if (as_list) free(slab);
    else Py_DECREF(cap);
    free(txts); free(lens); free(offs); free(cnts);
    return res;
}

typedef struct {
    PyObject_HEAD
    TurboState st;
} TurboEngineObject;

static void engine_dealloc(TurboEngineObject *self) {
    state_release(&self->st);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *engine_load_dat(TurboEngineObject *self, PyObject *args) {
    return state_load_dat(&self->st, args);
}

static PyObject *engine_tokenize(TurboEngineObject *self, PyObject *arg) {
    return state_tokenize(&self->st, arg);
}

static PyObject *engine_tokenize_to_list(TurboEngineObject *self, PyObject *arg) {
    return state_tokenize_to_list(&self->st, arg);
}

static PyObject *engine_tokenize_batch(TurboEngineObject *self, PyObject *arg) {
    if (!PyList_Check(arg)) { PyErr_SetString(PyExc_TypeError, "Expected list[str]"); return NULL; }
    return state_tokenize_batch_impl(&self->st, arg, 0);
}

static PyObject *engine_tokenize_batch_to_list(TurboEngineObject *self, PyObject *arg) {
    if (!PyList_Check(arg)) { PyErr_SetString(PyExc_TypeError, "Expected list[str]"); return NULL; }
    return state_tokenize_batch_impl(&self->st, arg, 1);
}

static PyObject *engine_close(TurboEngineObject *self, PyObject *args) {
    state_release(&self->st);
    Py_RETURN_NONE;
}

static PyObject *format_hw_info(uint32_t intcache_sz) {
    char brand[49] = {0};
#if HAVE_X86
#ifdef _MSC_VER
    int regs[4] = {0};
    __cpuid(regs, 0x80000000);
    if ((unsigned int)regs[0] >= 0x80000004u) {
        __cpuid(regs, 0x80000002); memcpy(brand,      regs, 16);
        __cpuid(regs, 0x80000003); memcpy(brand + 16, regs, 16);
        __cpuid(regs, 0x80000004); memcpy(brand + 32, regs, 16);
    }
#else
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid_max(0x80000000u, NULL) >= 0x80000004u) {
        __get_cpuid(0x80000002u, &a, &b, &c, &d);
        memcpy(brand,      &a, 4); memcpy(brand + 4,  &b, 4); memcpy(brand + 8,  &c, 4); memcpy(brand + 12, &d, 4);
        __get_cpuid(0x80000003u, &a, &b, &c, &d);
        memcpy(brand + 16, &a, 4); memcpy(brand + 20, &b, 4); memcpy(brand + 24, &c, 4); memcpy(brand + 28, &d, 4);
        __get_cpuid(0x80000004u, &a, &b, &c, &d);
        memcpy(brand + 32, &a, 4); memcpy(brand + 36, &b, 4); memcpy(brand + 40, &c, 4); memcpy(brand + 44, &d, 4);
    }
#endif
    size_t e = strlen(brand);
    while (e > 0 && brand[e - 1] == ' ') e--;
    brand[e] = '\0';
#endif
    if (!brand[0]) strcpy(brand, "Unknown CPU");
    char info[320];
    snprintf(info, sizeof(info), "%s [Turbo/v6.3/%s/Pool=%d intcache=%u]",
             brand,
#if HAVE_AVX2
             "AVX2",
#else
             "Scalar",
#endif
             g_num_workers + 1,
             intcache_sz);
    return PyUnicode_FromString(info);
}

static PyObject *engine_get_hardware_info(TurboEngineObject *self, PyObject *args) {
    return format_hw_info(self->st.intcache_sz);
}

static PyMethodDef engine_methods[] = {
    {"load_dat",               (PyCFunction)engine_load_dat,               METH_VARARGS, "Load DAT binary buffer"},
    {"tokenize",               (PyCFunction)engine_tokenize,               METH_O,       "Tokenize str -> numpy.ndarray[int32]"},
    {"tokenize_to_list",       (PyCFunction)engine_tokenize_to_list,       METH_O,       "Tokenize str -> list[int]"},
    {"tokenize_batch",         (PyCFunction)engine_tokenize_batch,         METH_O,       "Batch tokenize -> list[numpy.ndarray[int32]]"},
    {"tokenize_batch_to_list", (PyCFunction)engine_tokenize_batch_to_list, METH_O,       "Batch tokenize -> list[list[int]]"},
    {"close",                  (PyCFunction)engine_close,                  METH_NOARGS,  "Release DAT buffer"},
    {"get_hardware_info",      (PyCFunction)engine_get_hardware_info,      METH_NOARGS,  "Get CPU hardware telemetry"},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject TurboEngineType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "crayon_turbo.Engine",
    .tp_basicsize = sizeof(TurboEngineObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Independent CRAYON Turbo DAT tokenizer engine instance",
    .tp_dealloc = (destructor)engine_dealloc,
    .tp_methods = engine_methods,
    .tp_new = PyType_GenericNew,
};

static PyObject *py_load_dat(PyObject *self, PyObject *args) {
    return state_load_dat(&g_default_state, args);
}

static PyObject *py_tokenize(PyObject *self, PyObject *arg) {
    return state_tokenize(&g_default_state, arg);
}

static PyObject *py_tokenize_to_list(PyObject *self, PyObject *arg) {
    return state_tokenize_to_list(&g_default_state, arg);
}

static PyObject *py_tokenize_batch(PyObject *self, PyObject *arg) {
    if (!PyList_Check(arg)) { PyErr_SetString(PyExc_TypeError, "Expected list[str]"); return NULL; }
    return state_tokenize_batch_impl(&g_default_state, arg, 0);
}

static PyObject *py_tokenize_batch_to_list(PyObject *self, PyObject *arg) {
    if (!PyList_Check(arg)) { PyErr_SetString(PyExc_TypeError, "Expected list[str]"); return NULL; }
    return state_tokenize_batch_impl(&g_default_state, arg, 1);
}

static PyObject *py_get_hardware_info(PyObject *self, PyObject *args) {
    return format_hw_info(g_default_state.intcache_sz);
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
    "CRAYON Turbo Engine v6.3",
    -1,
    methods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit_crayon_turbo(void) {
    import_array();
    if (PyType_Ready(&TurboEngineType) < 0) return NULL;
    PyObject *m = PyModule_Create(&moduledef);
    if (m) Py_AtExit(_stop_pool);
    if (!m) return NULL;
    Py_INCREF(&TurboEngineType);
    if (PyModule_AddObject(m, "Engine", (PyObject *)&TurboEngineType) < 0) {
        Py_DECREF(&TurboEngineType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}

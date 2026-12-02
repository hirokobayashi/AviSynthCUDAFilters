// test_r032: NT (streaming) store A/B for KFM write-heavy AVX2 kernels.
// External review punch list #7: NT stores bypass the cache hierarchy; they help
// only when the written frame is NOT read back soon (LLC-exceeding working set),
// and can hurt when it is (LLC-resident, the real KFM pipeline case).
// Scenarios:
//   S1 "resident":  same 5+1 frame buffers looped many times   (~9MB working set)
//   S2 "streaming": buffers drawn from a large rotating pool   (~>LLC footprint)
// Kernels (verbatim fork forms, MergeStatic.cu): compare_frames, min_frames,
// merge_static. NT variant = final storeu -> _mm256_stream_si256 (+ _mm_sfence).
// Alignment: stream requires 32B alignment; test buffers are 64B aligned and
// pitches are multiples of 64, so q + y*pitch*4 + x is always 32B aligned here.
// Fork integration would need a runtime alignment check (fallback to storeu).

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <chrono>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#define __forceinline inline
#endif

// ---------- kernel: compare_frames (5 reads, 1 write) ----------
static void compare_storeu(uint8_t* dst, const uint8_t* const* srcs, int n, int pitch, int width, int height) {
    for (int y = 0; y < height; ++y) {
        const uint8_t* r0 = srcs[0] + (size_t)y * pitch;
        const uint8_t* r1 = srcs[1] + (size_t)y * pitch;
        const uint8_t* r2 = srcs[2] + (size_t)y * pitch;
        const uint8_t* r3 = srcs[3] + (size_t)y * pitch;
        const uint8_t* r4 = srcs[4] + (size_t)y * pitch;
        uint8_t* q = dst + (size_t)y * pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(r2 + x));
            __m256i d = _mm256_loadu_si256((const __m256i*)(r3 + x));
            __m256i e = _mm256_loadu_si256((const __m256i*)(r4 + x));
            __m256i mn = _mm256_min_epu8(_mm256_min_epu8(a, b), _mm256_min_epu8(c, _mm256_min_epu8(d, e)));
            __m256i mx = _mm256_max_epu8(_mm256_max_epu8(a, b), _mm256_max_epu8(c, _mm256_max_epu8(d, e)));
            _mm256_storeu_si256((__m256i*)(q + x), _mm256_sub_epi8(mx, mn));
        }
        for (; x < width; ++x) {
            int mn = 255, mx = 0;
            for (int k = 0; k < 5; ++k) { int v = srcs[k][(size_t)y * pitch + x]; mn = std::min(mn, v); mx = std::max(mx, v); }
            q[x] = (uint8_t)(mx - mn);
        }
    }
    (void)n;
}

static void compare_nt(uint8_t* dst, const uint8_t* const* srcs, int n, int pitch, int width, int height) {
    for (int y = 0; y < height; ++y) {
        const uint8_t* r0 = srcs[0] + (size_t)y * pitch;
        const uint8_t* r1 = srcs[1] + (size_t)y * pitch;
        const uint8_t* r2 = srcs[2] + (size_t)y * pitch;
        const uint8_t* r3 = srcs[3] + (size_t)y * pitch;
        const uint8_t* r4 = srcs[4] + (size_t)y * pitch;
        uint8_t* q = dst + (size_t)y * pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(r2 + x));
            __m256i d = _mm256_loadu_si256((const __m256i*)(r3 + x));
            __m256i e = _mm256_loadu_si256((const __m256i*)(r4 + x));
            __m256i mn = _mm256_min_epu8(_mm256_min_epu8(a, b), _mm256_min_epu8(c, _mm256_min_epu8(d, e)));
            __m256i mx = _mm256_max_epu8(_mm256_max_epu8(a, b), _mm256_max_epu8(c, _mm256_max_epu8(d, e)));
            _mm256_stream_si256((__m256i*)(q + x), _mm256_sub_epi8(mx, mn));
        }
        for (; x < width; ++x) {
            int mn = 255, mx = 0;
            for (int k = 0; k < 5; ++k) { int v = srcs[k][(size_t)y * pitch + x]; mn = std::min(mn, v); mx = std::max(mx, v); }
            q[x] = (uint8_t)(mx - mn);
        }
    }
    _mm_sfence();
    (void)n;
}

// ---------- kernel: min_frames (3 reads, 1 write) ----------
static void min_storeu(uint8_t* dst, const uint8_t* const* srcs, int n, int pitch, int width, int height) {
    for (int y = 0; y < height; ++y) {
        uint8_t* q = dst + (size_t)y * pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(srcs[0] + (size_t)y * pitch + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(srcs[1] + (size_t)y * pitch + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(srcs[2] + (size_t)y * pitch + x));
            _mm256_storeu_si256((__m256i*)(q + x), _mm256_min_epu8(a, _mm256_min_epu8(b, c)));
        }
        for (; x < width; ++x) {
            q[x] = (uint8_t)std::min(std::min(srcs[0][(size_t)y * pitch + x], srcs[1][(size_t)y * pitch + x]), srcs[2][(size_t)y * pitch + x]);
        }
    }
    (void)n;
}

static void min_nt(uint8_t* dst, const uint8_t* const* srcs, int n, int pitch, int width, int height) {
    for (int y = 0; y < height; ++y) {
        uint8_t* q = dst + (size_t)y * pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(srcs[0] + (size_t)y * pitch + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(srcs[1] + (size_t)y * pitch + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(srcs[2] + (size_t)y * pitch + x));
            _mm256_stream_si256((__m256i*)(q + x), _mm256_min_epu8(a, _mm256_min_epu8(b, c)));
        }
        for (; x < width; ++x) {
            q[x] = (uint8_t)std::min(std::min(srcs[0][(size_t)y * pitch + x], srcs[1][(size_t)y * pitch + x]), srcs[2][(size_t)y * pitch + x]);
        }
    }
    _mm_sfence();
    (void)n;
}

// ---------- kernel: merge_static (3 reads, 1 write; i16 direct form r029) ----------
static void merge_storeu(uint8_t* dst, const uint8_t* r30buf, const uint8_t* r60buf, const uint8_t* flbuf, int pitch, int width, int height) {
    const __m256i v128 = _mm256_set1_epi16(128), v64 = _mm256_set1_epi16(64);
    for (int y = 0; y < height; ++y) {
        const uint8_t* r30 = r30buf + (size_t)y * pitch;
        const uint8_t* r60 = r60buf + (size_t)y * pitch;
        const uint8_t* rfl = flbuf + (size_t)y * pitch;
        uint8_t* rd = dst + (size_t)y * pitch;
        int b = 0;
        for (; b + 32 <= width; b += 32) {
            __m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b)));
            __m256i c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b + 16)));
            __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b)));
            __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b + 16)));
            __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b)));
            __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b + 16)));
            c0 = _mm256_min_epu16(c0, v128);
            c1 = _mm256_min_epu16(c1, v128);
            __m256i t0 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c0, a0), _mm256_mullo_epi16(_mm256_sub_epi16(v128, c0), w0)));
            __m256i t1 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c1, a1), _mm256_mullo_epi16(_mm256_sub_epi16(v128, c1), w1)));
            t0 = _mm256_srli_epi16(t0, 7);
            t1 = _mm256_srli_epi16(t1, 7);
            _mm256_storeu_si256((__m256i*)(rd + b), _mm256_permute4x64_epi64(_mm256_packus_epi16(t0, t1), 0xD8));
        }
        for (; b < width; ++b) {
            int c = rfl[b] > 128 ? 128 : rfl[b], v30 = r30[b], v60 = r60[b];
            rd[b] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
        }
    }
}

static void merge_nt(uint8_t* dst, const uint8_t* r30buf, const uint8_t* r60buf, const uint8_t* flbuf, int pitch, int width, int height) {
    const __m256i v128 = _mm256_set1_epi16(128), v64 = _mm256_set1_epi16(64);
    for (int y = 0; y < height; ++y) {
        const uint8_t* r30 = r30buf + (size_t)y * pitch;
        const uint8_t* r60 = r60buf + (size_t)y * pitch;
        const uint8_t* rfl = flbuf + (size_t)y * pitch;
        uint8_t* rd = dst + (size_t)y * pitch;
        int b = 0;
        for (; b + 32 <= width; b += 32) {
            __m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b)));
            __m256i c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b + 16)));
            __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b)));
            __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b + 16)));
            __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b)));
            __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b + 16)));
            c0 = _mm256_min_epu16(c0, v128);
            c1 = _mm256_min_epu16(c1, v128);
            __m256i t0 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c0, a0), _mm256_mullo_epi16(_mm256_sub_epi16(v128, c0), w0)));
            __m256i t1 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c1, a1), _mm256_mullo_epi16(_mm256_sub_epi16(v128, c1), w1)));
            t0 = _mm256_srli_epi16(t0, 7);
            t1 = _mm256_srli_epi16(t1, 7);
            _mm256_stream_si256((__m256i*)(rd + b), _mm256_permute4x64_epi64(_mm256_packus_epi16(t0, t1), 0xD8));
        }
        for (; b < width; ++b) {
            int c = rfl[b] > 128 ? 128 : rfl[b], v30 = r30[b], v60 = r60[b];
            rd[b] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
        }
    }
    _mm_sfence();
}

// ---------- harness ----------
static uint8_t* alloc_aligned(size_t n) {
    void* p = nullptr;
#if defined(_MSC_VER)
    p = _aligned_malloc(n, 64);
#else
    if (posix_memalign(&p, 64, n)) p = nullptr;
#endif
    if (!p) { fprintf(stderr, "alloc failed\n"); exit(1); }
    return (uint8_t*)p;
}
static void free_aligned(void* q) {
#if defined(_MSC_VER)
    _aligned_free(q);
#else
    free(q);
#endif
}

typedef std::chrono::high_resolution_clock clk;

static double bench_ms(void (*fn)(void*), void* ctx, int reps) {
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        auto t0 = clk::now();
        fn(ctx);
        auto t1 = clk::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best = std::min(best, ms);
    }
    return best;
}

struct Ctx {
    // S1: fixed buffers. S2: rotating pool.
    int scenario;            // 1 = resident, 2 = streaming
    int width, height, pitch;
    uint8_t* dst;
    const uint8_t* srcs[5];  // resident mode
    const uint8_t* s30, *s60, *sfl;
    // pool
    std::vector<uint8_t*> pool;   // for S2: many src frames
    int pool_i = 0;
    int which;               // 0=compare,1=min,2=merge
};

static const uint8_t* next_src(Ctx& c, int k) {
    if (c.scenario == 1) return c.srcs[k];
    // S2: rotate through the pool so every iteration touches fresh lines
    uint8_t* p = c.pool[c.pool_i % c.pool.size()];
    c.pool_i += 1;
    return p;
}

static void run_compare(void* v) {
    Ctx& c = *(Ctx*)v;
    const uint8_t* s[5];
    for (int k = 0; k < 5; ++k) s[k] = next_src(c, k);
    if (c.which == 10) compare_storeu(c.dst, s, 5, c.pitch, c.width, c.height);
    else compare_nt(c.dst, s, 5, c.pitch, c.width, c.height);
}

static void run_min(void* v) {
    Ctx& c = *(Ctx*)v;
    const uint8_t* s[3];
    for (int k = 0; k < 3; ++k) s[k] = next_src(c, k);
    if (c.which == 10) min_storeu(c.dst, s, 3, c.pitch, c.width, c.height);
    else min_nt(c.dst, s, 3, c.pitch, c.width, c.height);
}

static void run_merge(void* v) {
    Ctx& c = *(Ctx*)v;
    if (c.which == 10) merge_storeu(c.dst, c.s30, c.s60, c.sfl, c.pitch, c.width, c.height);
    else merge_nt(c.dst, c.s30, c.s60, c.sfl, c.pitch, c.width, c.height);
}

int main() {
    const int W = 1440 * 4;   // full Y+U+V byte width like the fork (width in uchar4 * 4)
    const int H = 1080;
    const int PITCH = (W + 63) & ~63;
    const size_t FRAME = (size_t)PITCH * H;

    // ---- correctness: NT output == storeu output (both scenarios' kernels are
    // the same math; only the store differs), compare all three kernels ----
    {
        uint8_t *d0 = alloc_aligned(FRAME), *d1 = alloc_aligned(FRAME);
        std::vector<uint8_t*> s(5);
        for (auto& p : s) { p = alloc_aligned(FRAME); for (size_t i = 0; i < FRAME; ++i) p[i] = (uint8_t)(rand() & 0xFF); }
        const uint8_t* s5[5] = { s[0], s[1], s[2], s[3], s[4] };
        compare_storeu(d0, s5, 5, PITCH, W, H); memset(d1, 0xAB, FRAME);
        compare_nt(d1, s5, 5, PITCH, W, H);
        if (memcmp(d0, d1, FRAME)) { printf("FAIL compare output mismatch\n"); return 1; }
        min_storeu(d0, s5, 3, PITCH, W, H); memset(d1, 0xAB, FRAME);
        min_nt(d1, s5, 3, PITCH, W, H);
        if (memcmp(d0, d1, FRAME)) { printf("FAIL min output mismatch\n"); return 1; }
        merge_storeu(d0, s[0], s[1], s[2], PITCH, W, H); memset(d1, 0xAB, FRAME);
        merge_nt(d1, s[0], s[1], s[2], PITCH, W, H);
        if (memcmp(d0, d1, FRAME)) { printf("FAIL merge output mismatch\n"); return 1; }
        printf("correctness: ALL MATCH (compare/min/merge, NT == storeu byte-for-byte)\n");
        for (uint8_t* p : s) free_aligned(p);
        free_aligned(d0); free_aligned(d1);
    }

    // ---- bench ----
    for (int scenario = 1; scenario <= 2; ++scenario) {
        Ctx c = {};
        c.scenario = scenario;
        c.width = W; c.height = H; c.pitch = PITCH;
        c.dst = alloc_aligned(FRAME);
        if (scenario == 1) {
            for (int k = 0; k < 5; ++k) { c.srcs[k] = alloc_aligned(FRAME); for (size_t i = 0; i < FRAME; ++i) ((uint8_t*)c.srcs[k])[i] = (uint8_t)(rand() & 0xFF); }
            c.s30 = c.srcs[0]; c.s60 = c.srcs[1]; c.sfl = c.srcs[2];
        } else {
            // pool sized to exceed LLC comfortably (~200MB)
            const int POOL = 48;
            for (int k = 0; k < POOL; ++k) { uint8_t* p = alloc_aligned(FRAME); for (size_t i = 0; i < FRAME; ++i) p[i] = (uint8_t)(rand() & 0xFF); c.pool.push_back(p); }
            c.s30 = c.pool[0]; c.s60 = c.pool[1]; c.sfl = c.pool[2];
        }
        const char* sn = scenario == 1 ? "S1 resident (~9MB WS)" : "S2 streaming (~pool >> LLC)";
        struct { const char* name; void (*fn)(void*); } ks[3] = {
            { "compare(5R1W)", run_compare }, { "min(3R1W)", run_min }, { "merge(3R1W)", run_merge }
        };
        printf("\n=== scenario %s ===\n", sn);
        for (auto& k : ks) {
            for (int variant = 0; variant < 2; ++variant) {
                c.which = variant == 0 ? 10 : 11;   // 10 = storeu, 11 = NT
                // S2: reset rotation index per measurement
                double ms = bench_ms(k.fn, &c, 3);
                printf("%-16s %-5s %8.3f ms\n", k.name, variant == 0 ? "reg" : "NT", ms);
            }
        }
        // cleanup
        if (scenario == 1) { for (int k = 0; k < 5; ++k) free_aligned((void*)c.srcs[k]); }
        else { for (auto p : c.pool) free_aligned(p); }
        free_aligned(c.dst);
    }
    printf("\nr032 NT-store A/B complete\n");
    return 0;
}

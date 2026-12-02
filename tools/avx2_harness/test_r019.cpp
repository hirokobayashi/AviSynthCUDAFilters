// test_r019.cpp - TDD tests for amt_analyze_noise_v2 (r019: vector-accumulator horizontal sum)
// Scalar reference copied VERBATIM from DecombeUCF.cu cpu_analyze_noise.
// Build: cl /O2 /EHsc /arch:AVX2 /I C:\tools\cuda124\v12.4\include test_r019.cpp
// Run:   test_r019.exe          (functional tests)
//        test_r019.exe bench    (throughput comparison)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <vector_functions.h>
#include <immintrin.h>
#include <windows.h>

typedef unsigned char uchar;
static inline int4 operator+(int4 a, int4 b) { int4 r = { a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w }; return r; }
static inline int4 operator-(int4 a, int4 b) { int4 r = { a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w }; return r; }
static __device__ __host__ int4 to_int(uchar4 a) { int4 r = { a.x, a.y, a.z, a.w }; return r; }
static __device__ __host__ int4 abs_i4(int4 v) { int4 r = { v.x >= 0 ? v.x : -v.x, v.y >= 0 ? v.y : -v.y, v.z >= 0 ? v.z : -v.z, v.w >= 0 ? v.w : -v.w }; return r; }
static inline int hsum(int4 v) { return v.x + v.y + v.z + v.w; }

static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static inline uint64_t rnd() {
  g_state ^= g_state << 13; g_state ^= g_state >> 7; g_state ^= g_state << 17;
  return g_state;
}
static int g_fail = 0, g_total = 0;
static void report(const char* name, long long cases, int bad) {
  ++g_total;
  printf("  %-28s cases=%lld bad=%d %s\n", name, cases, bad, bad ? "FAIL" : "PASS");
  if (bad) ++g_fail;
}

// ============================================================
// SCALAR REFERENCE - verbatim from DecombeUCF.cu cpu_analyze_noise
// ============================================================
void cpu_analyze_noise_ref(uint64_t* result,
    const uchar4* src0, const uchar4* src1, const uchar4* src2,
    int width, int height, int pitch) {
    uint64_t sum0 = 0, sum1 = 0, sumR0 = 0, sumR1 = 0;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            auto s0 = to_int(src0[x + y * pitch]);
            auto s1 = to_int(src1[x + y * pitch]);
            auto s2 = to_int(src2[x + y * pitch]);

            int4 m128 = { -128, -128, -128, -128 };
            sum0 += hsum(abs_i4(s0 + m128));
            sum1 += hsum(abs_i4(s1 + m128));
            sumR0 += hsum(abs_i4(s1 - s0));
            sumR1 += hsum(abs_i4(s2 - s1));
        }
    }
    result[0] += sum0;
    result[1] += sum1;
    result[2] += sumR0;
    result[3] += sumR1;
}

// ============================================================
// NEW KERNEL r019: vector accumulators + 8 groups/iter
// ============================================================
// n0 = |s0-128| in i32 (max 128 per comp); accumulate across the whole row in
// __m256i (i32 lanes). Row of 480 groups = 60 iters x 8 comps x 128 = 61,440 max
// per lane — far below i32 overflow (even 4K rows are fine). Flush per row.
void amt_analyze_noise_v2(uint64_t* result,
    const uchar4* src0, const uchar4* src1, const uchar4* src2,
    int width, int height, int pitch) {
    __m256i vm128 = _mm256_set1_epi32(-128);
    uint64_t sum0 = 0, sum1 = 0, sumR0 = 0, sumR1 = 0;
    for (int y = 0; y < height; ++y) {
        const uchar4* r0 = src0 + y * pitch;
        const uchar4* r1 = src1 + y * pitch;
        const uchar4* r2 = src2 + y * pitch;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i accR0 = _mm256_setzero_si256();
        __m256i accR1 = _mm256_setzero_si256();
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            // 8 uchar4-groups = 32 bytes = 4 chunks of 8 bytes (each cvt -> 8 int32 = 2 groups)
            for (int ch = 0; ch < 4; ++ch) {
                int xx = x + ch * 2;
                __m256i a0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(r0 + xx)));
                __m256i a1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(r1 + xx)));
                __m256i a2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(r2 + xx)));
                acc0 = _mm256_add_epi32(acc0, _mm256_abs_epi32(_mm256_add_epi32(a0, vm128)));
                acc1 = _mm256_add_epi32(acc1, _mm256_abs_epi32(_mm256_add_epi32(a1, vm128)));
                accR0 = _mm256_add_epi32(accR0, _mm256_abs_epi32(_mm256_sub_epi32(a1, a0)));
                accR1 = _mm256_add_epi32(accR1, _mm256_abs_epi32(_mm256_sub_epi32(a2, a1)));
            }
        }
        // horizontal sum of the 4 accumulators (once per row)
        {
            __m256i t = _mm256_hadd_epi32(acc0, acc1);
            __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
            sum0 += (uint64_t)(_mm_cvtsi128_si32(lo) + _mm_extract_epi32(lo, 1));
            sum1 += (uint64_t)(_mm_extract_epi32(lo, 2) + _mm_extract_epi32(lo, 3));
        }
        {
            __m256i t = _mm256_hadd_epi32(accR0, accR1);
            __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
            sumR0 += (uint64_t)(_mm_cvtsi128_si32(lo) + _mm_extract_epi32(lo, 1));
            sumR1 += (uint64_t)(_mm_extract_epi32(lo, 2) + _mm_extract_epi32(lo, 3));
        }
        for (; x < width; ++x) {
            auto s0 = to_int(r0[x]);
            auto s1 = to_int(r1[x]);
            auto s2 = to_int(r2[x]);
            int4 m128 = { -128, -128, -128, -128 };
            sum0 += hsum(abs_i4(s0 + m128));
            sum1 += hsum(abs_i4(s1 + m128));
            sumR0 += hsum(abs_i4(s1 - s0));
            sumR1 += hsum(abs_i4(s2 - s1));
        }
    }
    result[0] += sum0;
    result[1] += sum1;
    result[2] += sumR0;
    result[3] += sumR1;
}

// ============================================================
// r018 kernel copy (verbatim from DecombeUCF.cu) for bench comparison
// ============================================================
void amt_analyze_noise_avx2(uint64_t* result,
    const uchar4* src0, const uchar4* src1, const uchar4* src2,
    int width, int height, int pitch) {
    __m256i vm128 = _mm256_set1_epi32(-128);
    uint64_t sum0 = 0, sum1 = 0, sumR0 = 0, sumR1 = 0;
    for (int y = 0; y < height; ++y) {
        const uchar4* r0 = src0 + y * pitch;
        const uchar4* r1 = src1 + y * pitch;
        const uchar4* r2 = src2 + y * pitch;
        int x = 0;
        for (; x + 4 <= width; x += 4) {
            for (int ch = 0; ch < 2; ++ch) {
                int xx = x + ch * 2;
                __m256i s0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(r0 + xx)));
                __m256i s1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(r1 + xx)));
                __m256i s2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(r2 + xx)));
                __m256i n0 = _mm256_abs_epi32(_mm256_add_epi32(s0, vm128));
                __m256i n1 = _mm256_abs_epi32(_mm256_add_epi32(s1, vm128));
                __m256i q0 = _mm256_abs_epi32(_mm256_sub_epi32(s1, s0));
                __m256i q1 = _mm256_abs_epi32(_mm256_sub_epi32(s2, s1));
                __m128i h;
                __m256i t;
                t = _mm256_hadd_epi32(n0, n0);
                h = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
                sum0 += (uint64_t)(_mm_cvtsi128_si32(h) + _mm_extract_epi32(h, 1));
                t = _mm256_hadd_epi32(n1, n1);
                h = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
                sum1 += (uint64_t)(_mm_cvtsi128_si32(h) + _mm_extract_epi32(h, 1));
                t = _mm256_hadd_epi32(q0, q0);
                h = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
                sumR0 += (uint64_t)(_mm_cvtsi128_si32(h) + _mm_extract_epi32(h, 1));
                t = _mm256_hadd_epi32(q1, q1);
                h = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
                sumR1 += (uint64_t)(_mm_cvtsi128_si32(h) + _mm_extract_epi32(h, 1));
            }
        }
        for (; x < width; ++x) {
            auto s0 = to_int(r0[x]);
            auto s1 = to_int(r1[x]);
            auto s2 = to_int(r2[x]);
            int4 m128 = { -128, -128, -128, -128 };
            sum0 += hsum(abs_i4(s0 + m128));
            sum1 += hsum(abs_i4(s1 + m128));
            sumR0 += hsum(abs_i4(s1 - s0));
            sumR1 += hsum(abs_i4(s2 - s1));
        }
    }
    result[0] += sum0;
    result[1] += sum1;
    result[2] += sumR0;
    result[3] += sumR1;
}

// ============================================================
// TESTS
// ============================================================
static void test_analyze_noise_v2() {
    int bad = 0; long long cases = 0;
    int widths[] = { 1, 3, 7, 8, 9, 15, 16, 17, 100, 480, 481 };
    int pitch = 512;
    int height = 10;
    size_t bufsz = (size_t)pitch * (height + 2) * 4 + 256;
    unsigned char *s0 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *s1 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *s2 = (unsigned char*)_aligned_malloc(bufsz, 32);
    for (int wi = 0; wi < 11; ++wi) {
        int width = widths[wi];
        for (int pat = 0; pat < 4; ++pat) {
            for (size_t i = 0; i < bufsz; ++i) {
                unsigned char v;
                if (pat == 0) v = (unsigned char)rnd();
                else if (pat == 1) v = (i & 1) ? 255 : 0;
                else if (pat == 2) v = 128;
                else v = (unsigned char)(i & 0xFF);
                s0[i] = v; s1[i] = (unsigned char)rnd(); s2[i] = (unsigned char)rnd();
            }
            uint64_t r1[4] = { 100, 200, 300, 400 };
            uint64_t r2[4] = { 100, 200, 300, 400 };
            cpu_analyze_noise_ref(r1, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, width, height, pitch);
            amt_analyze_noise_v2(r2, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, width, height, pitch);
            ++cases;
            for (int k = 0; k < 4; ++k) {
                if (r1[k] != r2[k]) {
                    ++bad;
                    if (bad <= 4) printf("    mismatch w=%d pat=%d acc[%d]: scalar=%llu v2=%llu\n", width, pat, k,
                        (unsigned long long)r1[k], (unsigned long long)r2[k]);
                }
            }
        }
    }
    _aligned_free(s0); _aligned_free(s1); _aligned_free(s2);
    report("analyze_noise_v2 (frame)", cases, bad);
}

// long-row overflow guard: i32 accumulation over a huge row must not wrap
static void test_overflow_guard() {
    int bad = 0; long long cases = 0;
    int width = 2000, height = 4, pitch = 2008;
    size_t bufsz = (size_t)pitch * (height + 2) * 4 + 256;
    unsigned char *s0 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *s1 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *s2 = (unsigned char*)_aligned_malloc(bufsz, 32);
    for (size_t i = 0; i < bufsz; ++i) { s0[i] = 0; s1[i] = 255; s2[i] = 255; }
    uint64_t r1[4] = { 0, 0, 0, 0 };
    uint64_t r2[4] = { 0, 0, 0, 0 };
    cpu_analyze_noise_ref(r1, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, width, height, pitch);
    amt_analyze_noise_v2(r2, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, width, height, pitch);
    ++cases;
    for (int k = 0; k < 4; ++k) if (r1[k] != r2[k]) {
        ++bad;
        printf("    mismatch acc[%d]: scalar=%llu v2=%llu\n", k, (unsigned long long)r1[k], (unsigned long long)r2[k]);
    }
    if (r1[0] != 4096000ull) { ++bad; printf("    unexpected sum0=%llu\n", (unsigned long long)r1[0]); }
    _aligned_free(s0); _aligned_free(s1); _aligned_free(s2);
    report("overflow_guard (2000w)", cases, bad);
}

// ---- bench mode: r018 kernel (current) vs v2 ----
static double now_ms() {
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return 1000.0 * t.QuadPart / f.QuadPart;
}
static void bench() {
    const int W = 480, H = 270, P = 512;
    size_t bufsz = (size_t)P * (H + 2) * 4 + 256;
    unsigned char *s0 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *s1 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *s2 = (unsigned char*)_aligned_malloc(bufsz, 32);
    for (size_t i = 0; i < bufsz; ++i) { s0[i] = (unsigned char)rnd(); s1[i] = (unsigned char)rnd(); s2[i] = (unsigned char)rnd(); }
    const int iters = 300;
    double t0, t1, t2;
    uint64_t r[4] = { 0,0,0,0 };
    t0 = now_ms();
    for (int i = 0; i < iters; ++i) amt_analyze_noise_avx2(r, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, W, H, P);
    t1 = now_ms();
    for (int i = 0; i < iters; ++i) amt_analyze_noise_v2(r, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, W, H, P);
    t2 = now_ms();
    printf("analyze_noise: r018(hadd-per-chunk) %.1f ms  v2(vector-acc) %.1f ms  (%.2fx)\n", t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1));
    t0 = now_ms();
    for (int i = 0; i < iters; ++i) cpu_analyze_noise_ref(r, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, W, H, P);
    t2 = now_ms();
    printf("analyze_noise: v2 vs scalar %.2fx\n", (t2 - t1) / (t1 - t0));
    _aligned_free(s0); _aligned_free(s1); _aligned_free(s2);
}

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "bench")) { bench(); return 0; }
    printf("r019 functional tests (analyze_noise v2)\n");
    test_analyze_noise_v2();
    test_overflow_guard();
    printf("\n%s (%d test groups, %d failed)\n", g_fail ? "TESTS_FAILED" : "ALL_TESTS_PASSED", g_total, g_fail);
    return g_fail ? 1 : 0;
}

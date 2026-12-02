// test_r018.cpp - TDD functional tests for AVX2 kernels: cpu_remove_combe2 / cpu_calc_combe / cpu_analyze_noise
// Scalar references copied VERBATIM from KFM sources (CombingAnalyze.cu / KFMFilterBase.cu / DecombeUCF.cu).
// Build: cl /O2 /EHsc /arch:AVX2 /I C:\tools\cuda124\v12.4\include test_r018.cpp
// Run:   test_r018.exe          (functional tests)
//        test_r018.exe bench    (throughput comparison)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cuda_runtime_api.h>
#include <vector_functions.h>
#include <immintrin.h>
#include <windows.h>

// ---- host-side helpers matching nvcc semantics ----
typedef unsigned char uchar;
typedef unsigned short ushort;
static inline int4 operator+(int4 a, int4 b) { int4 r = { a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w }; return r; }
static inline int4 operator*(int4 a, int b) { int4 r = { a.x*b, a.y*b, a.z*b, a.w*b }; return r; }
static inline int4 operator-(int4 a, int4 b) { int4 r = { a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w }; return r; }
static inline int4 operator>>(int4 a, int s) { int4 r = { a.x>>s, a.y>>s, a.z>>s, a.w>>s }; return r; }
static __device__ __host__ int4 to_int(uchar4 a) { int4 r = { a.x, a.y, a.z, a.w }; return r; }
static inline int4 abs_i4(int4 v) { int4 r = { v.x >= 0 ? v.x : -v.x, v.y >= 0 ? v.y : -v.y, v.z >= 0 ? v.z : -v.z, v.w >= 0 ? v.w : -v.w }; return r; }
static inline int4 clamp_i4(int4 v, int lo, int hi) {
  int4 r = { v.x < lo ? lo : (v.x > hi ? hi : v.x),
             v.y < lo ? lo : (v.y > hi ? hi : v.y),
             v.z < lo ? lo : (v.z > hi ? hi : v.z),
             v.w < lo ? lo : (v.w > hi ? hi : v.w) };
  return r;
}
static inline uchar4 VHelper_uchar4_cast_to(int4 a) {
    uchar4 r = { (uchar)a.x, (uchar)a.y, (uchar)a.z, (uchar)a.w };
    return r;
}
static uint64_t g_state = 0x123456789abcdefull;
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
// SCALAR REFERENCES - copied VERBATIM from KFM source
// ============================================================

// CombingAnalyze.cu:1989
__device__ __host__ int BinomialMerge_ref(int a, int b, int c) {
    return (a + 2 * b + c + 2) >> 2;
}

// CombingAnalyze.cu:1995 (u8 instantiation; 1-row padded buffer semantics)
void cpu_remove_combe2_ref(uint8_t* __restrict dst,
    const uint8_t* __restrict src, int width, int height, int pitch,
    const uchar2* __restrict combe, int c_pitch, int thcombe) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int score = combe[(x >> 2) + (y >> 2) * c_pitch].x;
            if (score >= thcombe) {
                dst[x + y * pitch] = BinomialMerge_ref(
                    src[x + (y - 1) * pitch],
                    src[x + y * pitch],
                    src[x + (y + 1) * pitch]);
            } else {
                dst[x + y * pitch] = src[x + y * pitch];
            }
        }
    }
}

// KFMFilterBase.cuh:126
static int4 CalcCombe_ref(int4 a, int4 b, int4 c, int4 d, int4 e) {
  return abs_i4(a + c * 4 + e - (b + d) * 3);
}

// KFMFilterBase.cu:698 (reads y-2..y+2 unclamped - padded buffer semantics)
void cpu_calc_combe_ref(uchar4* dst, const uchar4* src, int width, int height, int pitch) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int4 combe = CalcCombe_ref(
                to_int(src[x + (y - 2) * pitch]),
                to_int(src[x + (y - 1) * pitch]),
                to_int(src[x + (y + 0) * pitch]),
                to_int(src[x + (y + 1) * pitch]),
                to_int(src[x + (y + 2) * pitch]));

            int4 tmp = clamp_i4(combe >> 2, 0, 255);
            dst[x + y * pitch] = VHelper_uchar4_cast_to(tmp);
        }
    }
}

// DecombeUCF.cu:777
__host__ __device__ int dev_horizontal_sum_ref(int4 s) {
    return s.x + s.y + s.z + s.w;
}

// DecombeUCF.cu:780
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
            sum0 += dev_horizontal_sum_ref(abs_i4(s0 + m128));
            sum1 += dev_horizontal_sum_ref(abs_i4(s1 + m128));
            sumR0 += dev_horizontal_sum_ref(abs_i4(s1 - s0));
            sumR1 += dev_horizontal_sum_ref(abs_i4(s2 - s1));
        }
    }
    result[0] += sum0;
    result[1] += sum1;
    result[2] += sumR0;
    result[3] += sumR1;
}

// ============================================================
// AVX2 IMPLEMENTATIONS UNDER TEST (to be integrated into KFM)
// ============================================================

// amt_remove_combe2_avx2: u8, 32 px per iteration.
// score = combe[(x>>2) + (y>>2)*c_pitch].x  (block-constant per 4x4);
// if score >= thcombe: dst = BinomialMerge(src[y-1], src[y], src[y+1]) = (a+2b+c+2)>>2
// else copy. Row-neighborhood reads are UNCLAMPED like scalar (caller pads).
void amt_remove_combe2_avx2(uint8_t* __restrict dst,
    const uint8_t* __restrict src, int width, int height, int pitch,
    const uchar2* __restrict combe, int c_pitch, int thcombe) {
    const __m256i v2 = _mm256_set1_epi16(2);
    for (int y = 0; y < height; ++y) {
        const uint8_t* sr = src + y * pitch;
        uint8_t* dr = dst + y * pitch;
        const uchar2* crow = combe + (y >> 2) * c_pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            // score mask: 8 block scores cover this 32-px window
            const uchar2* p = crow + (x >> 2);
            int sc[8] = { p[0].x, p[1].x, p[2].x, p[3].x, p[4].x, p[5].x, p[6].x, p[7].x };
            unsigned char maskb[32];
            for (int k = 0; k < 32; ++k) maskb[k] = (sc[k >> 2] >= thcombe) ? 0xFF : 0x00;
            __m256i maskv = _mm256_loadu_si256((const __m256i*)maskb);
            // fast path: uniform mask (all merge or all copy)
            unsigned all = 0, none = 0;
            for (int k = 0; k < 8; ++k) { all += (sc[k] >= thcombe); none += (sc[k] < thcombe); }
            if (none == 8) {
                _mm256_storeu_si256((__m256i*)(dr + x),
                    _mm256_loadu_si256((const __m256i*)(sr + x)));
                continue;
            }
            __m256i va = _mm256_loadu_si256((const __m256i*)(sr + (x - pitch)));   // y-1
            __m256i vb = _mm256_loadu_si256((const __m256i*)(sr + x));             // y
            __m256i vc = _mm256_loadu_si256((const __m256i*)(sr + (x + pitch)));   // y+1
            // BinomialMerge = (a + 2b + c + 2) >> 2 per u8 lane, widen to u16 (exact: max 511+2 < 65536)
            __m256i a16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(va));
            __m256i b16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vb));
            __m256i c16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vc));
            __m256i a16h = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(va, 1));
            __m256i b16h = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vb, 1));
            __m256i c16h = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vc, 1));
            __m256i s0 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a16, _mm256_add_epi16(_mm256_slli_epi16(b16, 1), c16)), v2), 2);
            __m256i s1 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a16h, _mm256_add_epi16(_mm256_slli_epi16(b16h, 1), c16h)), v2), 2);
            // pack back to u8 (values <= 255, exact); per-lane packus + unpacklo fix
            __m256i pk0 = _mm256_packus_epi16(s0, s0);
            __m128i f0 = _mm_unpacklo_epi64(_mm256_castsi256_si128(pk0), _mm256_extracti128_si256(pk0, 1));
            __m256i pk1 = _mm256_packus_epi16(s1, s1);
            __m128i f1 = _mm_unpacklo_epi64(_mm256_castsi256_si128(pk1), _mm256_extracti128_si256(pk1, 1));
            __m256i merged = _mm256_set_m128i(f1, f0);
            __m256i out = _mm256_blendv_epi8(vb, merged, maskv);
            _mm256_storeu_si256((__m256i*)(dr + x), out);
        }
        // scalar tail
        for (; x < width; ++x) {
            int score = crow[x >> 2].x;
            if (score >= thcombe) {
                dr[x] = BinomialMerge_ref(sr[x - pitch], sr[x], sr[x + pitch]);
            } else {
                dr[x] = sr[x];
            }
        }
    }
}

// amt_calc_combe_avx2: uchar4 groups, 4 groups (16 bytes/row) per iteration, i32 path.
// width is in uchar4-group units (width4). combe = |a + c*4 + e - (b+d)*3| over rows
// y-2..y+2 (UNCLAMPED reads like scalar); out = clamp(combe >> 2, 0, 255).
void amt_calc_combe_avx2(uchar4* dst, const uchar4* src, int width, int height, int pitch) {
    const __m256i v4 = _mm256_set1_epi32(4);
    const __m256i v3 = _mm256_set1_epi32(3);
    const __m256i v255 = _mm256_set1_epi32(255);
    const __m256i v0 = _mm256_setzero_si256();
    for (int y = 0; y < height; ++y) {
        const uchar4* rm2 = src + (y - 2) * pitch;
        const uchar4* rm1 = src + (y - 1) * pitch;
        const uchar4* r0 = src + y * pitch;
        const uchar4* rp1 = src + (y + 1) * pitch;
        const uchar4* rp2 = src + (y + 2) * pitch;
        uchar4* dr = dst + y * pitch;
        int x = 0;
        for (; x + 4 <= width; x += 4) {
            // two 2-group chunks (8 bytes each) per row
            int32_t tmpout[4];
            for (int ch = 0; ch < 2; ++ch) {
                int xx = x + ch * 2;
                __m256i a = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rm2 + xx)));
                __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rm1 + xx)));
                __m256i c = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(r0 + xx)));
                __m256i d = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rp1 + xx)));
                __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rp2 + xx)));
                __m256i combe = _mm256_add_epi32(_mm256_add_epi32(a, _mm256_mullo_epi32(c, v4)), e);
                __m256i bd3 = _mm256_mullo_epi32(_mm256_add_epi32(b, d), v3);
                combe = _mm256_abs_epi32(_mm256_sub_epi32(combe, bd3));
                __m256i tmp = _mm256_max_epi32(_mm256_srai_epi32(combe, 2), v0);
                tmp = _mm256_min_epi32(tmp, v255);
                __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(tmp), _mm256_extracti128_si256(tmp, 1));
                __m128i b8 = _mm_packus_epi16(p16, p16);
                *(int64_t*)&tmpout[ch * 2] = _mm_cvtsi128_si64(b8);
            }
            _mm_storeu_si128((__m128i*)(dr + x), _mm_loadu_si128((const __m128i*)tmpout));
        }
        // scalar tail
        for (; x < width; ++x) {
            int4 combe = CalcCombe_ref(to_int(rm2[x]), to_int(rm1[x]), to_int(r0[x]), to_int(rp1[x]), to_int(rp2[x]));
            int4 tmp = clamp_i4(combe >> 2, 0, 255);
            dr[x] = VHelper_uchar4_cast_to(tmp);
        }
    }
}

// amt_analyze_noise_avx2: 3 uchar4-group planes -> 4 uint64 accumulators.
// width is in uchar4-group units. 4 groups (16 bytes/row) per iteration, 2 chunks.
// sum0 = sum hsum(|s0-128|), sum1 = hsum(|s1-128|), sumR0 = hsum(|s1-s0|), sumR1 = hsum(|s2-s1|).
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
            sum0 += dev_horizontal_sum_ref(abs_i4(s0 + m128));
            sum1 += dev_horizontal_sum_ref(abs_i4(s1 + m128));
            sumR0 += dev_horizontal_sum_ref(abs_i4(s1 - s0));
            sumR1 += dev_horizontal_sum_ref(abs_i4(s2 - s1));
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

static bool buf_eq(const unsigned char* a, const unsigned char* b, int n, int& firstbad) {
    for (int i = 0; i < n; ++i) if (a[i] != b[i]) { firstbad = i; return false; }
    firstbad = -1; return true;
}

// BinomialMerge value-level: sampled exhaustive (a,b,c over stride) + boundary-heavy
static void test_binomial_merge() {
    int bad = 0; long long cases = 0;
    unsigned char edges[] = { 0, 1, 2, 126, 127, 128, 129, 200, 254, 255 };
    int ne = sizeof(edges) / sizeof(edges[0]);
    for (int i = 0; i < ne; ++i) for (int j = 0; j < ne; ++j) for (int k = 0; k < ne; ++k) {
        int a = edges[i], b = edges[j], c = edges[k];
        int r = (a + 2 * b + c + 2) >> 2;
        ++cases;
        if (r < 0 || r > 255) { ++bad; if (bad <= 3) printf("    out of range a=%d b=%d c=%d r=%d\n", a, b, c, r); }
    }
    for (long long i = 0; i < 100000; ++i) {
        int a = (int)(rnd() % 256), b = (int)(rnd() % 256), c = (int)(rnd() % 256);
        int r = (a + 2 * b + c + 2) >> 2;
        ++cases;
        if (r < 0 || r > 255) ++bad;
    }
    report("binomial_merge (range)", cases, bad);
}

// remove_combe2 frame-level: u8, padded buffers (1 row before/after), widths incl. non-mult-32, thresh edges
static void test_remove_combe2() {
    int bad = 0; long long cases = 0;
    int widths[] = { 8, 24, 31, 32, 33, 63, 64, 100, 480 };
    int pitch = 512;
    int height = 12;  // rows 1..12 valid; row 0 = pad before, row 13 = pad after
    int total_rows = height + 2;
    int threshes[] = { 0, 1, 127, 128, 254, 255 };
    size_t bufsz = (size_t)pitch * (total_rows + 2) + 256;
    size_t combe_w = 512 / 4 + 8;
    unsigned char *src = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d1 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d2 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *com = (unsigned char*)_aligned_malloc(combe_w * 16 * 2 + 256, 32);
    for (int wi = 0; wi < 9; ++wi) {
        int width = widths[wi];
        for (int ti = 0; ti < 6; ++ti) {
            int th = threshes[ti];
            for (int pat = 0; pat < 3; ++pat) {
                for (size_t i = 0; i < bufsz; ++i) src[i] = (unsigned char)rnd();
                for (size_t i = 0; i < combe_w * 16 * 2; i += 2) {
                    unsigned char score;
                    if (pat == 0) score = (unsigned char)(th - 1 < 0 ? 0 : th - 1);        // all below
                    else if (pat == 1) score = (unsigned char)(th > 255 ? 255 : th);       // all above-or-eq
                    else score = (unsigned char)rnd();                                      // mixed
                    com[i] = score;
                    com[i + 1] = (unsigned char)rnd();
                }
                memset(d1, 0x77, bufsz); memset(d2, 0x77, bufsz);
                cpu_remove_combe2_ref(d1 + pitch, src + pitch, width, height, pitch, (const uchar2*)com, combe_w, th);
                amt_remove_combe2_avx2(d2 + pitch, src + pitch, width, height, pitch, (const uchar2*)com, combe_w, th);
                ++cases;
                int firstbad;
                if (!buf_eq(d1, d2, (int)bufsz, firstbad)) {
                    ++bad;
                    if (bad <= 3) {
                        int row = firstbad / pitch, col = firstbad % pitch;
                        printf("    mismatch w=%d th=%d pat=%d @byte %d (row %d col %d): d1=%02x d2=%02x\n",
                            width, th, pat, firstbad, row, col, d1[firstbad], d2[firstbad]);
                    }
                }
            }
        }
    }
    _aligned_free(src); _aligned_free(d1); _aligned_free(d2); _aligned_free(com);
    report("remove_combe2 (frame)", cases, bad);
}

// calc_combe frame-level: uchar4, 2-row pads, width4 units
static void test_calc_combe() {
    int bad = 0; long long cases = 0;
    int widths4[] = { 1, 7, 8, 9, 15, 16, 100 };  // width4 units
    int pitch = 512;
    int height = 12;
    int total_rows = height + 4;  // 2 before + 2 after
    size_t bufsz = (size_t)pitch * (total_rows + 2) * 4 + 256;
    unsigned char *src = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d1 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d2 = (unsigned char*)_aligned_malloc(bufsz, 32);
    for (int wi = 0; wi < 7; ++wi) {
        int width = widths4[wi];
        for (int pat = 0; pat < 3; ++pat) {
            for (size_t i = 0; i < bufsz; ++i) {
                unsigned char v;
                if (pat == 0) v = (unsigned char)rnd();
                else if (pat == 1) v = (i & 1) ? 255 : 0;
                else v = 128;
                src[i] = v;
            }
            memset(d1, 0x77, bufsz); memset(d2, 0x77, bufsz);
            cpu_calc_combe_ref((uchar4*)(d1 + 2 * pitch * 4), (const uchar4*)(src + 2 * pitch * 4), width, height, pitch);
            amt_calc_combe_avx2((uchar4*)(d2 + 2 * pitch * 4), (const uchar4*)(src + 2 * pitch * 4), width, height, pitch);
            ++cases;
            int firstbad;
            if (!buf_eq(d1, d2, (int)bufsz, firstbad)) {
                ++bad;
                if (bad <= 3) printf("    mismatch w4=%d pat=%d @byte %d: d1=%02x d2=%02x\n", width, pat, firstbad, d1[firstbad], d2[firstbad]);
            }
        }
    }
    _aligned_free(src); _aligned_free(d1); _aligned_free(d2);
    report("calc_combe (frame)", cases, bad);
}

// analyze_noise frame-level: 3 planes, uint64 results with += accumulate
static void test_analyze_noise() {
    int bad = 0; long long cases = 0;
    int widths[] = { 1, 7, 8, 9, 15, 16, 100, 480 };
    int pitch = 512;
    int height = 10;
    size_t bufsz = (size_t)pitch * (height + 2) * 4 + 256;
    unsigned char *s0 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *s1 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *s2 = (unsigned char*)_aligned_malloc(bufsz, 32);
    for (int wi = 0; wi < 8; ++wi) {
        int width = widths[wi];
        for (int pat = 0; pat < 3; ++pat) {
            for (size_t i = 0; i < bufsz; ++i) {
                unsigned char v;
                if (pat == 0) v = (unsigned char)rnd();
                else if (pat == 1) v = (i & 1) ? 255 : 0;
                else v = 128;
                s0[i] = v; s1[i] = (unsigned char)rnd(); s2[i] = (unsigned char)rnd();
            }
            uint64_t r1[4] = { 100, 200, 300, 400 };
            uint64_t r2[4] = { 100, 200, 300, 400 };
            cpu_analyze_noise_ref(r1, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, width, height, pitch);
            amt_analyze_noise_avx2(r2, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, width, height, pitch);
            ++cases;
            for (int k = 0; k < 4; ++k) {
                if (r1[k] != r2[k]) {
                    ++bad;
                    if (bad <= 4) printf("    mismatch w=%d pat=%d acc[%d]: scalar=%llu avx2=%llu\n", width, pat, k,
                        (unsigned long long)r1[k], (unsigned long long)r2[k]);
                }
            }
        }
    }
    _aligned_free(s0); _aligned_free(s1); _aligned_free(s2);
    report("analyze_noise (frame)", cases, bad);
}

// ---- bench mode ----
static double now_ms() {
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return 1000.0 * t.QuadPart / f.QuadPart;
}
static void bench() {
    const int W = 480, H = 270, P = 512;
    size_t bufsz = (size_t)P * (H + 6) * 4 + 256;
    unsigned char *s = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *com = (unsigned char*)_aligned_malloc((W / 4 + 8) * (H / 4 + 4) * 2 + 256, 32);
    for (size_t i = 0; i < bufsz; ++i) s[i] = (unsigned char)rnd();
    for (size_t i = 0; i < (size_t)(W / 4 + 8) * (H / 4 + 4) * 2; i += 2) { com[i] = (unsigned char)rnd(); com[i + 1] = (unsigned char)rnd(); }
    const int iters = 100;
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) cpu_remove_combe2_ref(d + P, s + P, W, H, P, (const uchar2*)com, W / 4 + 8, 128);
    double t1 = now_ms();
    for (int i = 0; i < iters; ++i) amt_remove_combe2_avx2(d + P, s + P, W, H, P, (const uchar2*)com, W / 4 + 8, 128);
    double t2 = now_ms();
    printf("remove_combe2: scalar %.1f ms  avx2 %.1f ms  (%.2fx)\n", t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1));
    t0 = now_ms();
    for (int i = 0; i < iters; ++i) cpu_calc_combe_ref((uchar4*)(d + 2 * P * 4), (const uchar4*)(s + 2 * P * 4), W / 4, H, P);
    t1 = now_ms();
    for (int i = 0; i < iters; ++i) amt_calc_combe_avx2((uchar4*)(d + 2 * P * 4), (const uchar4*)(s + 2 * P * 4), W / 4, H, P);
    t2 = now_ms();
    printf("calc_combe: scalar %.1f ms  avx2 %.1f ms  (%.2fx)\n", t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1));
    t0 = now_ms();
    for (int i = 0; i < iters; ++i) cpu_analyze_noise_ref((uint64_t*)d, (const uchar4*)s, (const uchar4*)(s + P * 4), (const uchar4*)(s + 2 * P * 4), W / 4, H, P);
    t1 = now_ms();
    for (int i = 0; i < iters; ++i) amt_analyze_noise_avx2((uint64_t*)d, (const uchar4*)s, (const uchar4*)(s + P * 4), (const uchar4*)(s + 2 * P * 4), W / 4, H, P);
    t2 = now_ms();
    printf("analyze_noise: scalar %.1f ms  avx2 %.1f ms  (%.2fx)\n", t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1));
    _aligned_free(s); _aligned_free(d); _aligned_free(com);
}

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "bench")) { bench(); return 0; }
    printf("r018 functional tests (AVX2 vs scalar references)\n");
    test_binomial_merge();
    test_remove_combe2();
    test_calc_combe();
    test_analyze_noise();
    printf("\n%s (%d test groups, %d failed)\n", g_fail ? "TESTS_FAILED" : "ALL_TESTS_PASSED", g_total, g_fail);
    return g_fail ? 1 : 0;
}




// test_r024.cpp - TDD tests for r024 performance recommendations (external review)
// ① analyze_frame SAD block-sums  ② analyze_noise SAD  ③ analyze_diff hsum hoist
// ④ calc_combe clamp removal      ⑤ permute4x64 pack  ⑥ apply_uvcoefs_420 maddubs
// Scalar references: verbatim from CombingAnalyze.cu / DecombeUCF.cu / KFMFilterBase.cu.
// Build (WSL): g++ -O2 -mavx2 -mpopcnt -o test_r024 test_r024.cpp
// Run:         ./test_r024          (functional)
//              ./test_r024 bench    (current vs r024 throughput)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <vector>
#include <immintrin.h>
#if defined(_MSC_VER)
static inline int POPCNT32(unsigned x) { return (int)__popcnt(x); }
#else
static inline int POPCNT32(unsigned x) { return __builtin_popcount(x); }
#endif

typedef unsigned char uchar;
typedef uint32_t u32g;   // uchar4 proxy (little-endian lane order)
struct uchar4x { uint8_t x, y, z, w; };
static inline u32g g_get(const uchar4x* p, int i) { const u32g* q = (const u32g*)p; return q[i]; }

static inline int lane(u32g g, int j) { return (g >> (8 * j)) & 0xFF; }
static inline u32g g_make(int l0, int l1, int l2, int l3) {
    return (u32g)((l0 & 0xFF) | ((l1 & 0xFF) << 8) | ((l2 & 0xFF) << 16) | ((u32g)(l3 & 0xFF) << 24));
}

static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static inline uint64_t rnd() {
    g_state ^= g_state << 13; g_state ^= g_state >> 7; g_state ^= g_state << 17;
    return g_state;
}
static int g_fail = 0, g_total = 0;
static void report(const char* name, long long cases, int bad) {
    ++g_total;
    printf("  %-32s cases=%lld bad=%d %s\n", name, cases, bad, bad ? "FAIL" : "PASS");
    if (bad) ++g_fail;
}

// ============================================================
// Part A: analyze_frame — scalar reference (verbatim block logic)
// ============================================================
enum { DC_OVERLAP = 4, DC_BLOCK_SIZE = 8 };
static inline int ad_i(int a, int b) { return a > b ? a - b : b - a; }
static inline int calc_combe_ref(int L0, int L1, int L2, int L3, int L4, int L5, int L6, int L7) {
    int diff8 = ad_i(L0, L7);
    int diffT = ad_i(L0, L1) + ad_i(L1, L2) + ad_i(L2, L3) + ad_i(L3, L4)
              + ad_i(L4, L5) + ad_i(L5, L6) + ad_i(L6, L7) - diff8;
    int diffE = ad_i(L0, L2) + ad_i(L2, L4) + ad_i(L4, L6) + ad_i(L6, L7) - diff8;
    int diffO = ad_i(L0, L1) + ad_i(L1, L3) + ad_i(L3, L5) + ad_i(L5, L7) - diff8;
    return diffT - diffE - diffO;
}
static inline int calc_diff_ref(int L00, int L10, int L01, int L11, int L02, int L12, int L03, int L13) {
    return ad_i(L00, L10) + ad_i(L01, L11) + ad_i(L02, L12) + ad_i(L03, L13);
}
static inline int clamp255(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

static void store_block(uint8_t* flag, int fpitch, int bx, int by, int shift, int s0, int s1, int s2, int s3) {
    flag[(bx + 1) * 2 + (2 * (by + 1) + 0) * fpitch + 0 + shift] = (uint8_t)clamp255(s0 >> 8);
    flag[(bx + 1) * 2 + (2 * (by + 1) + 0) * fpitch + 1 + shift] = (uint8_t)clamp255(s1 >> 8);
    flag[(bx + 1) * 2 + (2 * (by + 1) + 1) * fpitch + 0 + shift] = (uint8_t)clamp255(s2 >> 8);
    flag[(bx + 1) * 2 + (2 * (by + 1) + 1) * fpitch + 1 + shift] = (uint8_t)clamp255(s3 >> 8);
}
static void block_scalar(uint8_t* flag, int fpitch, const uint8_t* f0, const uint8_t* f1,
    int pitch, int bx, int by, int shift, int parity) {
    int sum[4] = { 0, 0, 0, 0 };
    for (int tx = 0; tx < DC_BLOCK_SIZE; ++tx) {
        int x = bx * DC_OVERLAP + tx, y = by * DC_OVERLAP;
        int tmp = calc_combe_ref(f0[x + (y+0)*pitch], f0[x + (y+1)*pitch], f0[x + (y+2)*pitch], f0[x + (y+3)*pitch],
                                 f0[x + (y+4)*pitch], f0[x + (y+5)*pitch], f0[x + (y+6)*pitch], f0[x + (y+7)*pitch]);
        if (parity) sum[0] += tmp; else sum[2] += tmp;
        if (parity) {
            sum[2] += calc_combe_ref(f1[x + (y+0)*pitch], f0[x + (y+1)*pitch], f1[x + (y+2)*pitch], f0[x + (y+3)*pitch],
                                     f1[x + (y+4)*pitch], f0[x + (y+5)*pitch], f1[x + (y+6)*pitch], f0[x + (y+7)*pitch]);
        } else {
            sum[0] += calc_combe_ref(f0[x + (y+0)*pitch], f1[x + (y+1)*pitch], f0[x + (y+2)*pitch], f1[x + (y+3)*pitch],
                                     f0[x + (y+4)*pitch], f1[x + (y+5)*pitch], f0[x + (y+6)*pitch], f1[x + (y+7)*pitch]);
        }
        sum[1] += calc_diff_ref(f0[x + (y+0)*pitch], f1[x + (y+0)*pitch],
                                f0[x + (y+2)*pitch], f1[x + (y+2)*pitch],
                                f0[x + (y+4)*pitch], f1[x + (y+4)*pitch],
                                f0[x + (y+6)*pitch], f1[x + (y+6)*pitch]);
        sum[3] += calc_diff_ref(f0[x + (y+1)*pitch], f1[x + (y+1)*pitch],
                                f0[x + (y+3)*pitch], f1[x + (y+3)*pitch],
                                f0[x + (y+5)*pitch], f1[x + (y+5)*pitch],
                                f0[x + (y+7)*pitch], f1[x + (y+7)*pitch]);
    }
    store_block(flag, fpitch, bx, by, shift, sum[0], sum[1], sum[2], sum[3]);
}
static void scalar_analyze(uint8_t* flag, int fpitch, const uint8_t* f0, const uint8_t* f1, int pitch,
    int nBlkX, int nBlkY, int shift, int parity) {
    for (int by = 0; by < nBlkY - 1; ++by)
        for (int bx = 0; bx < nBlkX - 1; ++bx)
            block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, parity);
}
// ============================================================
static inline int i4_lane(u32g g, int j) { return (int)((g >> (8 * j)) & 0xFF); }
static void cpu_analyze_noise_ref(uint64_t* result,
    const uchar4x* src0, const uchar4x* src1, const uchar4x* src2,
    int width, int height, int pitch) {
    uint64_t sum0 = 0, sum1 = 0, sumR0 = 0, sumR1 = 0;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int s0 = 0, s1 = 0, sR0 = 0, sR1 = 0;
            u32g g0 = g_get(src0, x + y * pitch), g1 = g_get(src1, x + y * pitch), g2 = g_get(src2, x + y * pitch);
            for (int j = 0; j < 4; ++j) {
                s0 += abs(i4_lane(g0, j) - 128); s1 += abs(i4_lane(g1, j) - 128); sR0 += abs(i4_lane(g1, j) - i4_lane(g0, j)); sR1 += abs(i4_lane(g2, j) - i4_lane(g1, j));
            }
            sum0 += (uint64_t)s0;
            sum1 += (uint64_t)s1;
            sumR0 += (uint64_t)sR0;
            sumR1 += (uint64_t)sR1;
        }
    }
    result[0] += sum0; result[1] += sum1; result[2] += sumR0; result[3] += sumR1;
}
static void analyze_noise_sad(uint64_t* result,
    const uchar4x* src0, const uchar4x* src1, const uchar4x* src2,
    int width, int height, int pitch) {
    const __m256i v128b = _mm256_set1_epi8((char)-128);   // 0x80 byte
    uint64_t sum0 = 0, sum1 = 0, sumR0 = 0, sumR1 = 0;
    for (int y = 0; y < height; ++y) {
        const uint8_t* r0 = (const uint8_t*)(src0 + y * pitch);
        const uint8_t* r1 = (const uint8_t*)(src1 + y * pitch);
        const uint8_t* r2 = (const uint8_t*)(src2 + y * pitch);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i aR0 = _mm256_setzero_si256(), aR1 = _mm256_setzero_si256();
        uint64_t t0q = 0, t1q = 0;
        uint64_t tR0q = 0, tR1q = 0;
        int x = 0, nb = width * 4;
        for (; x + 32 <= nb; x += 32) {
            __m256i s0 = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i s1 = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i s2 = _mm256_loadu_si256((const __m256i*)(r2 + x));
            a0 = _mm256_add_epi64(a0, _mm256_sad_epu8(s0, v128b));
            a1 = _mm256_add_epi64(a1, _mm256_sad_epu8(s1, v128b));
            aR0 = _mm256_add_epi64(aR0, _mm256_sad_epu8(s1, s0));
            aR1 = _mm256_add_epi64(aR1, _mm256_sad_epu8(s2, s1));
        }
        for (; x + 8 <= nb; x += 8) {
            __m128i s0 = _mm_loadl_epi64((const __m128i*)(r0 + x));
            __m128i s1 = _mm_loadl_epi64((const __m128i*)(r1 + x));
            __m128i s2 = _mm_loadl_epi64((const __m128i*)(r2 + x));
            const __m128i b128 = _mm_set1_epi8((char)-128);
            t0q += (uint64_t)_mm_cvtsi128_si64(_mm_sad_epu8(s0, b128));
            t1q += (uint64_t)_mm_cvtsi128_si64(_mm_sad_epu8(s1, b128));
            tR0q += (uint64_t)_mm_cvtsi128_si64(_mm_sad_epu8(s1, s0));
            tR1q += (uint64_t)_mm_cvtsi128_si64(_mm_sad_epu8(s2, s1));
        }
        for (; x < nb; ++x) {   // scalar tail: per byte
            int d0 = r0[x], d1 = r1[x], d2 = r2[x];
            sum0 += (uint64_t)abs(d0 - 128);
            sum1 += (uint64_t)abs(d1 - 128);
            sumR0 += (uint64_t)abs(d1 - d0);
            sumR1 += (uint64_t)abs(d2 - d1);
        }
        sum0 += (uint64_t)_mm256_extract_epi64(a0,0)+(uint64_t)_mm256_extract_epi64(a0,1)
              + (uint64_t)_mm256_extract_epi64(a0,2)+(uint64_t)_mm256_extract_epi64(a0,3);
        sum1 += (uint64_t)_mm256_extract_epi64(a1,0)+(uint64_t)_mm256_extract_epi64(a1,1)
              + (uint64_t)_mm256_extract_epi64(a1,2)+(uint64_t)_mm256_extract_epi64(a1,3);
        sumR0 += (uint64_t)_mm256_extract_epi64(aR0,0)+(uint64_t)_mm256_extract_epi64(aR0,1)
               + (uint64_t)_mm256_extract_epi64(aR0,2)+(uint64_t)_mm256_extract_epi64(aR0,3);
        sumR1 += (uint64_t)_mm256_extract_epi64(aR1,0)+(uint64_t)_mm256_extract_epi64(aR1,1)
               + (uint64_t)_mm256_extract_epi64(aR1,2)+(uint64_t)_mm256_extract_epi64(aR1,3);
        sum0 += t0q;
        sum1 += t1q;
        sumR0 += tR0q;
        sumR1 += tR1q;
    }
    result[0] += sum0; result[1] += sum1; result[2] += sumR0; result[3] += sumR1;
}

// r028 #2: analyze_noise with per-frame reduce hoist (extract x16 once at frame end)
static void analyze_noise_hoist(uint64_t* result,
    const uchar4x* src0, const uchar4x* src1, const uchar4x* src2,
    int width, int height, int pitch) {
    const __m256i v128b = _mm256_set1_epi8((char)-128);
    // r028: frame-level accumulators - each sad lane grows <= 2040/iter, a 4K frame
    // accumulates ~2.6e8 << 2^63, so the 16x extract per row becomes one pass at the end
    __m256i fa0 = _mm256_setzero_si256(), fa1 = _mm256_setzero_si256();
    __m256i faR0 = _mm256_setzero_si256(), faR1 = _mm256_setzero_si256();
    uint64_t sum0 = 0, sum1 = 0, sumR0 = 0, sumR1 = 0;
    for (int y = 0; y < height; ++y) {
        const uint8_t* r0 = (const uint8_t*)(src0 + y * pitch);
        const uint8_t* r1 = (const uint8_t*)(src1 + y * pitch);
        const uint8_t* r2 = (const uint8_t*)(src2 + y * pitch);
        uint64_t t0 = 0, t1 = 0, tR0 = 0, tR1 = 0;
        int x = 0, nb = width * 4;
        for (; x + 32 <= nb; x += 32) {
            __m256i s0 = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i s1 = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i s2 = _mm256_loadu_si256((const __m256i*)(r2 + x));
            fa0 = _mm256_add_epi64(fa0, _mm256_sad_epu8(s0, v128b));
            fa1 = _mm256_add_epi64(fa1, _mm256_sad_epu8(s1, v128b));
            faR0 = _mm256_add_epi64(faR0, _mm256_sad_epu8(s1, s0));
            faR1 = _mm256_add_epi64(faR1, _mm256_sad_epu8(s2, s1));
        }
        for (; x + 8 <= nb; x += 8) {
            __m128i s0 = _mm_loadl_epi64((const __m128i*)(r0 + x));
            __m128i s1 = _mm_loadl_epi64((const __m128i*)(r1 + x));
            __m128i s2 = _mm_loadl_epi64((const __m128i*)(r2 + x));
            const __m128i b128 = _mm_set1_epi8((char)-128);
            t0 += (uint64_t)_mm_cvtsi128_si64(_mm_sad_epu8(s0, b128));
            t1 += (uint64_t)_mm_cvtsi128_si64(_mm_sad_epu8(s1, b128));
            tR0 += (uint64_t)_mm_cvtsi128_si64(_mm_sad_epu8(s1, s0));
            tR1 += (uint64_t)_mm_cvtsi128_si64(_mm_sad_epu8(s2, s1));
        }
        for (; x < nb; ++x) {
            sum0 += (uint64_t)abs((int)r0[x] - 128);
            sum1 += (uint64_t)abs((int)r1[x] - 128);
            sumR0 += (uint64_t)abs((int)r1[x] - (int)r0[x]);
            sumR1 += (uint64_t)abs((int)r2[x] - (int)r1[x]);
        }
        sum0 += t0; sum1 += t1; sumR0 += tR0; sumR1 += tR1;
    }
    sum0 += (uint64_t)_mm256_extract_epi64(fa0, 0) + (uint64_t)_mm256_extract_epi64(fa0, 1)
         + (uint64_t)_mm256_extract_epi64(fa0, 2) + (uint64_t)_mm256_extract_epi64(fa0, 3);
    sum1 += (uint64_t)_mm256_extract_epi64(fa1, 0) + (uint64_t)_mm256_extract_epi64(fa1, 1)
         + (uint64_t)_mm256_extract_epi64(fa1, 2) + (uint64_t)_mm256_extract_epi64(fa1, 3);
    sumR0 += (uint64_t)_mm256_extract_epi64(faR0, 0) + (uint64_t)_mm256_extract_epi64(faR0, 1)
          + (uint64_t)_mm256_extract_epi64(faR0, 2) + (uint64_t)_mm256_extract_epi64(faR0, 3);
    sumR1 += (uint64_t)_mm256_extract_epi64(faR1, 0) + (uint64_t)_mm256_extract_epi64(faR1, 1)
          + (uint64_t)_mm256_extract_epi64(faR1, 2) + (uint64_t)_mm256_extract_epi64(faR1, 3);
    result[0] += sum0;
    result[1] += sum1;
    result[2] += sumR0;
    result[3] += sumR1;
}
// --- r015-style kernel (per-iteration hsum) for bench baseline, then hoisted r024 ---
static inline __m256i to_int_m256(const uchar4x* p) {
    __m128i t = _mm_loadl_epi64((const __m128i*)p);
    return _mm256_cvtepu8_epi32(t);
}
static inline __m256i combe256(__m256i a, __m256i b, __m256i c, __m256i d, __m256i e) {
    __m256i bd = _mm256_add_epi32(b, d);
    return _mm256_sub_epi32(_mm256_add_epi32(_mm256_add_epi32(a, _mm256_slli_epi32(c, 2)), e),
                            _mm256_add_epi32(bd, _mm256_slli_epi32(bd, 1)));
}
static inline uint64_t hsum256(__m256i v) {
    __m256i h = _mm256_add_epi64(_mm256_and_si256(v, _mm256_set1_epi64x(0xFFFFFFFF)), _mm256_srli_epi64(v, 32));
    __m128i l = _mm_add_epi64(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
    return (uint64_t)_mm_cvtsi128_si64(l) + (uint64_t)_mm_extract_epi64(l, 1);
}

// ===== Part B: analyze_diff i16 (4 groups/iter, 16B loads, madd flush) =====
typedef uint32_t u32g2;
static inline int gl2(u32g2 g, int j) { return (int)((g >> (8*j)) & 0xFF); }
static void analyze_diff_i16(uint64_t* result, const uchar4x* f0, const uchar4x* f1, int width, int height, int pitch) {
    uint64_t sum0 = 0, sum1 = 0;
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int y = 0; y < height; ++y) {
        const uchar4x* p0 = f0 + (size_t)(y - 2) * pitch;
        const uchar4x* p1 = f0 + (size_t)(y - 1) * pitch;
        const uchar4x* p2 = f0 + (size_t)(y + 0) * pitch;
        const uchar4x* p3 = f0 + (size_t)(y + 1) * pitch;
        const uchar4x* p4 = f0 + (size_t)(y + 2) * pitch;
        const uchar4x* q0 = ((y & 1) ? p0 : f1 + (size_t)(y - 2) * pitch);
        const uchar4x* q1 = ((y & 1) ? f1 + (size_t)(y - 1) * pitch : p1);
        const uchar4x* q2 = ((y & 1) ? p2 : f1 + (size_t)(y + 0) * pitch);
        const uchar4x* q3 = ((y & 1) ? f1 + (size_t)(y + 1) * pitch : p3);
        const uchar4x* q4 = ((y & 1) ? p4 : f1 + (size_t)(y + 2) * pitch);
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        __m256i a16_0 = _mm256_setzero_si256(), a16_1 = _mm256_setzero_si256();
        int flush = 0;
        int x = 0;
        for (; x + 4 <= width; x += 4) {
            __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p0 + x)));
            __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p1 + x)));
            __m256i c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p2 + x)));
            __m256i d = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p3 + x)));
            __m256i e = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p4 + x)));
            __m256i bd = _mm256_add_epi16(b, d);
            __m256i t = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(a, _mm256_slli_epi16(c, 2)), e), _mm256_add_epi16(bd, _mm256_slli_epi16(bd, 1)));
            __m256i a2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(q0 + x)));
            __m256i b2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(q1 + x)));
            __m256i c2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(q2 + x)));
            __m256i d2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(q3 + x)));
            __m256i e2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(q4 + x)));
            __m256i bd2 = _mm256_add_epi16(b2, d2);
            __m256i t2 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(a2, _mm256_slli_epi16(c2, 2)), e2), _mm256_add_epi16(bd2, _mm256_slli_epi16(bd2, 1)));
            a16_0 = _mm256_add_epi16(a16_0, _mm256_abs_epi16(t));
            a16_1 = _mm256_add_epi16(a16_1, _mm256_abs_epi16(t2));
            if (++flush == 20) {   // 20*1530 = 30600 < 32767: i16 accumulator safe
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
                a16_0 = _mm256_setzero_si256(); a16_1 = _mm256_setzero_si256();
                flush = 0;
            }
        }
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
        __m256i h0 = _mm256_add_epi64(_mm256_unpacklo_epi32(acc0, _mm256_setzero_si256()), _mm256_unpackhi_epi32(acc0, _mm256_setzero_si256()));
        __m256i h1 = _mm256_add_epi64(_mm256_unpacklo_epi32(acc1, _mm256_setzero_si256()), _mm256_unpackhi_epi32(acc1, _mm256_setzero_si256()));
        sum0 += (uint64_t)_mm256_extract_epi64(h0, 0) + _mm256_extract_epi64(h0, 1) + _mm256_extract_epi64(h0, 2) + _mm256_extract_epi64(h0, 3);
        sum1 += (uint64_t)_mm256_extract_epi64(h1, 0) + _mm256_extract_epi64(h1, 1) + _mm256_extract_epi64(h1, 2) + _mm256_extract_epi64(h1, 3);
        for (; x < width; ++x) {   // scalar tail (0-3 groups)
            int cs0 = 0, cs1 = 0;
            for (int j = 0; j < 4; ++j) {
                int A = gl2(((u32g2*)(p0+x))[0], j), B = gl2(((u32g2*)(p1+x))[0], j), C = gl2(((u32g2*)(p2+x))[0], j), D = gl2(((u32g2*)(p3+x))[0], j), E = gl2(((u32g2*)(p4+x))[0], j);
                int cb = A + 4*C + E - 3*(B+D); cs0 += cb < 0 ? -cb : cb;
                int A2 = gl2(((u32g2*)(q0+x))[0], j), B2 = gl2(((u32g2*)(q1+x))[0], j), C2 = gl2(((u32g2*)(q2+x))[0], j), D2 = gl2(((u32g2*)(q3+x))[0], j), E2 = gl2(((u32g2*)(q4+x))[0], j);
                int cb2 = A2 + 4*C2 + E2 - 3*(B2+D2); cs1 += cb2 < 0 ? -cb2 : cb2;
            }
            sum0 += cs0; sum1 += cs1;
        }
    }
    result[0] += sum0;
    result[1] += sum1;
}
// r028 #1: analyze_diff i16 with deduplicated widen between p-set and q-set
// y odd : q rows = (p0, f1[y-1], p2, f1[y+1], p4)  -> 5 p-widens + 2 f1-widens = 7/iter (was 10)
// y even: q rows = (f1[y-2], p1, f1[y], p3, f1[y+2]) -> 5 p-widens + 3 f1-widens = 8/iter (was 10)
static inline __m256i t28_wl(const uchar4x* p, int x) {
    return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p + x)));
}
static inline __m256i t28_combe16(__m256i a, __m256i b, __m256i c, __m256i d, __m256i e) {
    __m256i bd = _mm256_add_epi16(b, d);
    return _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(a, _mm256_slli_epi16(c, 2)), e),
        _mm256_add_epi16(bd, _mm256_slli_epi16(bd, 1)));
}
static void analyze_diff_i16_dedup(uint64_t* result, const uchar4x* f0, const uchar4x* f1,
    int width, int height, int pitch) {
    uint64_t sum0 = 0, sum1 = 0;
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int y = 0; y < height; ++y) {
        const uchar4x* p0 = f0 + (size_t)(y - 2) * pitch;
        const uchar4x* p1 = f0 + (size_t)(y - 1) * pitch;
        const uchar4x* p2 = f0 + (size_t)(y + 0) * pitch;
        const uchar4x* p3 = f0 + (size_t)(y + 1) * pitch;
        const uchar4x* p4 = f0 + (size_t)(y + 2) * pitch;
        const uchar4x* f1a = f1 + (size_t)(y - 2) * pitch;
        const uchar4x* f1b = f1 + (size_t)(y - 1) * pitch;
        const uchar4x* f1c = f1 + (size_t)(y + 0) * pitch;
        const uchar4x* f1d = f1 + (size_t)(y + 1) * pitch;
        const uchar4x* f1e = f1 + (size_t)(y + 2) * pitch;
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        __m256i a16_0 = _mm256_setzero_si256(), a16_1 = _mm256_setzero_si256();
        int flush = 0;
        int x = 0;
        if (y & 1) {
            for (; x + 4 <= width; x += 4) {
                __m256i w0 = t28_wl(p0, x), w1 = t28_wl(p1, x), w2 = t28_wl(p2, x), w3 = t28_wl(p3, x), w4 = t28_wl(p4, x);
                __m256i qb = t28_wl(f1b, x), qd = t28_wl(f1d, x);
                __m256i t = t28_combe16(w0, w1, w2, w3, w4);
                __m256i t2 = t28_combe16(w0, qb, w2, qd, w4);
                a16_0 = _mm256_add_epi16(a16_0, _mm256_abs_epi16(t));
                a16_1 = _mm256_add_epi16(a16_1, _mm256_abs_epi16(t2));
                if (++flush == 20) {
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
                    a16_0 = _mm256_setzero_si256(); a16_1 = _mm256_setzero_si256();
                    flush = 0;
                }
            }
        } else {
            for (; x + 4 <= width; x += 4) {
                __m256i w0 = t28_wl(p0, x), w1 = t28_wl(p1, x), w2 = t28_wl(p2, x), w3 = t28_wl(p3, x), w4 = t28_wl(p4, x);
                __m256i qa = t28_wl(f1a, x), qc = t28_wl(f1c, x), qe = t28_wl(f1e, x);
                __m256i t = t28_combe16(w0, w1, w2, w3, w4);
                __m256i t2 = t28_combe16(qa, w1, qc, w3, qe);
                a16_0 = _mm256_add_epi16(a16_0, _mm256_abs_epi16(t));
                a16_1 = _mm256_add_epi16(a16_1, _mm256_abs_epi16(t2));
                if (++flush == 20) {
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
                    a16_0 = _mm256_setzero_si256(); a16_1 = _mm256_setzero_si256();
                    flush = 0;
                }
            }
        }
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
        sum0 += (uint64_t)hsum256(acc0);
        sum1 += (uint64_t)hsum256(acc1);
        for (; x < width; ++x) {   // scalar tail (same form as the r027 test kernel)
            int cs0 = 0, cs1 = 0;
            for (int j = 0; j < 4; ++j) {
                int A = ((uint8_t*)&p0[x])[j], B = ((uint8_t*)&p1[x])[j], C = ((uint8_t*)&p2[x])[j], D = ((uint8_t*)&p3[x])[j], E = ((uint8_t*)&p4[x])[j];
                int cb = A + 4*C + E - 3*(B+D); cs0 += cb < 0 ? -cb : cb;
                const uchar4x* q0 = ((y & 1) ? p0 : f1a);
                const uchar4x* q1 = ((y & 1) ? f1b : p1);
                const uchar4x* q2 = ((y & 1) ? p2 : f1c);
                const uchar4x* q3 = ((y & 1) ? f1d : p3);
                const uchar4x* q4 = ((y & 1) ? p4 : f1e);
                int A2 = ((uint8_t*)&q0[x])[j], B2 = ((uint8_t*)&q1[x])[j], C2 = ((uint8_t*)&q2[x])[j], D2 = ((uint8_t*)&q3[x])[j], E2 = ((uint8_t*)&q4[x])[j];
                int cb2 = A2 + 4*C2 + E2 - 3*(B2+D2); cs1 += cb2 < 0 ? -cb2 : cb2;
            }
            sum0 += cs0; sum1 += cs1;
        }
    }
    result[0] += sum0;
    result[1] += sum1;
}
static inline __m256i amt_sad2(__m256i a, __m256i b) { return _mm256_sad_epu8(a, b); }
static inline __m256i combe32_sad(__m256i L0, __m256i L1, __m256i L2, __m256i L3,
                                  __m256i L4, __m256i L5, __m256i L6, __m256i L7) {
    // pos: A1..A5 (adjacent), D8 (ends);  neg: E0..E2 (even gaps), O1..O3 (odd gaps)
    __m256i pos = _mm256_add_epi64(amt_sad2(L1, L2), amt_sad2(L2, L3));
    pos = _mm256_add_epi64(pos, amt_sad2(L3, L4));
    pos = _mm256_add_epi64(pos, amt_sad2(L4, L5));
    pos = _mm256_add_epi64(pos, amt_sad2(L5, L6));
    pos = _mm256_add_epi64(pos, amt_sad2(L0, L7));   // D8
    __m256i neg = _mm256_add_epi64(amt_sad2(L0, L2), amt_sad2(L2, L4));
    neg = _mm256_add_epi64(neg, amt_sad2(L4, L6));
    neg = _mm256_add_epi64(neg, amt_sad2(L1, L3));
    neg = _mm256_add_epi64(neg, amt_sad2(L3, L5));
    neg = _mm256_add_epi64(neg, amt_sad2(L5, L7));
    return _mm256_sub_epi64(pos, neg);   // u64 wrap = two's complement; low 32 bits read as int
}
static inline __m256i diff32_sad(__m256i a0, __m256i b0, __m256i a1, __m256i b1,
                                 __m256i a2, __m256i b2, __m256i a3, __m256i b3) {
    __m256i t = _mm256_add_epi64(amt_sad2(a0, b0), amt_sad2(a1, b1));
    t = _mm256_add_epi64(t, amt_sad2(a2, b2));
    t = _mm256_add_epi64(t, amt_sad2(a3, b3));
    return t;
}
static inline int lane_epi64_as_int(__m256i v, int i) {
    const uint64_t q[4] = { _mm256_extract_epi64(v, 0), _mm256_extract_epi64(v, 1), _mm256_extract_epi64(v, 2), _mm256_extract_epi64(v, 3) }; return (int)(uint32_t)q[i];
}
static void analyze_sad(uint8_t* flag, int fpitch, const uint8_t* f0, const uint8_t* f1, int pitch,
    int nBlkX, int nBlkY, int shift, bool parity) {
    for (int by = 0; by < nBlkY - 1; ++by) {
        int y = by * DC_OVERLAP;
        for (int pass = 0; pass < 2; ++pass) {
            int bx = pass;
            for (; bx + 6 <= nBlkX - 2; bx += 8) {
                int x0 = bx * DC_OVERLAP;
                __m256i F0[8], F1[8];
                for (int k = 0; k < 8; ++k) {
                    F0[k] = _mm256_loadu_si256((const __m256i*)(f0 + (size_t)(y + k) * pitch + x0));
                    F1[k] = _mm256_loadu_si256((const __m256i*)(f1 + (size_t)(y + k) * pitch + x0));
                }
                __m256i cA = combe32_sad(F0[0], F0[1], F0[2], F0[3], F0[4], F0[5], F0[6], F0[7]);
                __m256i I0[8];
                for (int k = 0; k < 8; ++k)
                    I0[k] = (k % 2 == 0) ? (parity ? F1[k] : F0[k]) : (parity ? F0[k] : F1[k]);
                __m256i cB = combe32_sad(I0[0], I0[1], I0[2], I0[3], I0[4], I0[5], I0[6], I0[7]);
                __m256i dT = diff32_sad(F0[0], F1[0], F0[2], F1[2], F0[4], F1[4], F0[6], F1[6]);
                __m256i dB = diff32_sad(F0[1], F1[1], F0[3], F1[3], F0[5], F1[5], F0[7], F1[7]);
                int A_bx = lane_epi64_as_int(cA, 0), A_bx2 = lane_epi64_as_int(cA, 1),
                    A_bx4 = lane_epi64_as_int(cA, 2), A_bx6 = lane_epi64_as_int(cA, 3);
                int B_bx = lane_epi64_as_int(cB, 0), B_bx2 = lane_epi64_as_int(cB, 1),
                    B_bx4 = lane_epi64_as_int(cB, 2), B_bx6 = lane_epi64_as_int(cB, 3);
                int T0 = lane_epi64_as_int(dT, 0), T1 = lane_epi64_as_int(dT, 1),
                    T2 = lane_epi64_as_int(dT, 2), T3 = lane_epi64_as_int(dT, 3);
                int U0 = lane_epi64_as_int(dB, 0), U1 = lane_epi64_as_int(dB, 1),
                    U2 = lane_epi64_as_int(dB, 2), U3 = lane_epi64_as_int(dB, 3);
                int s0_0 = parity ? A_bx  : B_bx,   s2_0 = parity ? B_bx  : A_bx;
                int s0_1 = parity ? A_bx2 : B_bx2,  s2_1 = parity ? B_bx2 : A_bx2;
                int s0_2 = parity ? A_bx4 : B_bx4,  s2_2 = parity ? B_bx4 : A_bx4;
                int s0_3 = parity ? A_bx6 : B_bx6,  s2_3 = parity ? B_bx6 : A_bx6;
                store_block(flag, fpitch, bx,     by, shift, s0_0, T0, s2_0, U0);
                store_block(flag, fpitch, bx + 2, by, shift, s0_1, T1, s2_1, U1);
                store_block(flag, fpitch, bx + 4, by, shift, s0_2, T2, s2_2, U2);
                store_block(flag, fpitch, bx + 6, by, shift, s0_3, T3, s2_3, U3);
            }
            for (; bx <= nBlkX - 2; bx += 2)
                block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, parity);
        }
    }
}
// r028 #6: analyze_frame with lane32x4 (permutevar8x32 gather, no stack round-trip)
static inline __m128i t28_lane32x4(__m256i v) {
    // qword lane i's low dword = dword 2i -> gather dwords 0,2,4,6 into low 128
    return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(v,
        _mm256_setr_epi32(0, 2, 4, 6, 7, 7, 7, 7)));
}
static void analyze_sad_lanex4(uint8_t* flag, int fpitch, const uint8_t* f0, const uint8_t* f1, int pitch,
    int nBlkX, int nBlkY, int shift, bool parity) {
    for (int by = 0; by < nBlkY - 1; ++by) {
        int y = by * DC_OVERLAP;
        for (int pass = 0; pass < 2; ++pass) {
            int bx = pass;
            for (; bx + 6 <= nBlkX - 2; bx += 8) {
                int x0 = bx * DC_OVERLAP;
                __m256i F0[8], F1[8];
                for (int k = 0; k < 8; ++k) {
                    F0[k] = _mm256_loadu_si256((const __m256i*)(f0 + (size_t)(y + k) * pitch + x0));
                    F1[k] = _mm256_loadu_si256((const __m256i*)(f1 + (size_t)(y + k) * pitch + x0));
                }
                __m256i cA = combe32_sad(F0[0], F0[1], F0[2], F0[3], F0[4], F0[5], F0[6], F0[7]);
                __m256i I0[8];
                for (int k = 0; k < 8; ++k)
                    I0[k] = (k % 2 == 0) ? (parity ? F1[k] : F0[k]) : (parity ? F0[k] : F1[k]);
                __m256i cB = combe32_sad(I0[0], I0[1], I0[2], I0[3], I0[4], I0[5], I0[6], I0[7]);
                __m256i dT = diff32_sad(F0[0], F1[0], F0[2], F1[2], F0[4], F1[4], F0[6], F1[6]);
                __m256i dB = diff32_sad(F0[1], F1[1], F0[3], F1[3], F0[5], F1[5], F0[7], F1[7]);
                __m128i A4 = t28_lane32x4(cA), B4 = t28_lane32x4(cB);
                __m128i T4 = t28_lane32x4(dT), U4 = t28_lane32x4(dB);
                int A_bx = _mm_cvtsi128_si32(A4), A_bx2 = _mm_extract_epi32(A4, 1), A_bx4 = _mm_extract_epi32(A4, 2), A_bx6 = _mm_extract_epi32(A4, 3);
                int B_bx = _mm_cvtsi128_si32(B4), B_bx2 = _mm_extract_epi32(B4, 1), B_bx4 = _mm_extract_epi32(B4, 2), B_bx6 = _mm_extract_epi32(B4, 3);
                int T0 = _mm_cvtsi128_si32(T4), T1 = _mm_extract_epi32(T4, 1), T2 = _mm_extract_epi32(T4, 2), T3 = _mm_extract_epi32(T4, 3);
                int U0 = _mm_cvtsi128_si32(U4), U1 = _mm_extract_epi32(U4, 1), U2 = _mm_extract_epi32(U4, 2), U3 = _mm_extract_epi32(U4, 3);
                int s0_0 = parity ? A_bx : B_bx, s2_0 = parity ? B_bx : A_bx;
                int s0_1 = parity ? A_bx2 : B_bx2, s2_1 = parity ? B_bx2 : A_bx2;
                int s0_2 = parity ? A_bx4 : B_bx4, s2_2 = parity ? B_bx4 : A_bx4;
                int s0_3 = parity ? A_bx6 : B_bx6, s2_3 = parity ? B_bx6 : A_bx6;
                store_block(flag, fpitch, bx, by, shift, s0_0, T0, s2_0, U0);
                store_block(flag, fpitch, bx + 2, by, shift, s0_1, T1, s2_1, U1);
                store_block(flag, fpitch, bx + 4, by, shift, s0_2, T2, s2_2, U2);
                store_block(flag, fpitch, bx + 6, by, shift, s0_3, T3, s2_3, U3);
            }
            for (; bx <= nBlkX - 2; bx += 2)
                block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, parity);
        }
    }
}

// ===== bench frameworks =====
static void bench_now(const char* name, void(*fn)(uint8_t*, int, const uint8_t*, const uint8_t*, int, int, int, int, bool), double* out) {
    int nBlkX = 180, nBlkY = 68, shift = 0, parity = 1;
    int W = nBlkX * 4 + 16, H = nBlkY * 4 + 16, pitch = W + 13;
    std::vector<uint8_t> f0((size_t)pitch * H), f1((size_t)pitch * H);
    for (size_t i = 0; i < f0.size(); ++i) { f0[i] = rnd() & 0xFF; f1[i] = rnd() & 0xFF; }
    int fpitch = nBlkX * 2 + 4;
    std::vector<uint8_t> g((size_t)fpitch * (nBlkY * 2 + 4));
    const uint8_t* s0 = f0.data() + 8 * pitch + 8, * s1 = f1.data() + 8 * pitch + 8;
    fn(g.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift, parity);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 12; ++r) fn(g.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift, parity);
    auto t1 = std::chrono::steady_clock::now();
    *out = std::chrono::duration<double, std::milli>(t1 - t0).count() / 12.0;
    printf("%s: %.3f ms\\n", name, *out);
}
static void bench_adiff(const char* name, void(*fn)(uint64_t*, const uchar4x*, const uchar4x*, int, int, int), double* out) {
    int width = 360, height = 240, pitch = width + 8;
    std::vector<uchar4x> f0((size_t)pitch * (height + 4)), f1((size_t)pitch * (height + 4));
    for (size_t i = 0; i < f0.size(); ++i) { uint8_t r1 = rnd() & 0xFF, r2 = rnd() & 0xFF; f0[i] = {r1,r1,r1,r1}; f1[i] = {r2,r2,r2,r2}; }
    uint64_t res[2] = {0,0};
    fn(res, f0.data() + 2 * pitch, f1.data() + 2 * pitch, width, height, pitch);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 10; ++r) fn(res, f0.data() + 2 * pitch, f1.data() + 2 * pitch, width, height, pitch);
    auto t1 = std::chrono::steady_clock::now();
    *out = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;
    printf("%s: %.3f ms\\n", name, *out);
}
static void bench_noise(const char* name, void(*fn)(uint64_t*, const uchar4x*, const uchar4x*, const uchar4x*, int, int, int), double* out) {
    int width = 360, height = 240, pitch = width + 8;
    std::vector<uchar4x> s0((size_t)pitch * (height + 4)), s1((size_t)pitch * (height + 4)), s2((size_t)pitch * (height + 4));
    for (size_t i = 0; i < s0.size(); ++i) { uint8_t a = rnd() & 0xFF, b = rnd() & 0xFF, c = rnd() & 0xFF; s0[i] = {a,a,a,a}; s1[i] = {b,b,b,b}; s2[i] = {c,c,c,c}; }
    uint64_t res[4] = {0,0,0,0};
    fn(res, s0.data() + 2 * pitch, s1.data() + 2 * pitch, s2.data() + 2 * pitch, width, height, pitch);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 10; ++r) fn(res, s0.data() + 2 * pitch, s1.data() + 2 * pitch, s2.data() + 2 * pitch, width, height, pitch);
    auto t1 = std::chrono::steady_clock::now();
    *out = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;
    printf("%s: %.3f ms\\n", name, *out);
}

int main() {
    int fail = 0;
    // ---- Part 1: analyze_diff dedup-widen vs scalar (same reference as r027 Part B) ----
    {
        const int widths[] = { 1, 3, 5, 8, 9, 16, 21, 40 };
        int cnt = 0;
        for (int wi = 0; wi < 8; ++wi) for (int hi = 0; hi < 3; ++hi) {
            int width = widths[wi], height = 5 + hi, pitch = width + 3;
            std::vector<uchar4x> f0((size_t)pitch * (height + 4)), f1((size_t)pitch * (height + 4));
            for (size_t i = 0; i < f0.size(); ++i) { uint8_t r1 = rnd() & 0xFF, r2 = rnd() & 0xFF; f0[i] = {r1,r1,r1,r1}; f1[i] = {r2,r2,r2,r2}; }
            uint64_t r1_[2] = {0,0}, r2_[2] = {0,0};
            for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x)
                for (int j = 0; j < 4; ++j) {
                    int A = ((uint8_t*)&f0[(y-2+2)*pitch+x])[j], B = ((uint8_t*)&f0[(y-1+2)*pitch+x])[j], C = ((uint8_t*)&f0[(y+2)*pitch+x])[j], D = ((uint8_t*)&f0[(y+1+2)*pitch+x])[j], E = ((uint8_t*)&f0[(y+2+2)*pitch+x])[j];
                    int cb = A + 4*C + E - 3*(B+D); r1_[0] += (uint64_t)(cb < 0 ? -cb : cb);
                    const uchar4x* q0 = ((y&1) ? &f0[(y-2+2)*pitch+x] : &f1[(y-2+2)*pitch+x]);
                    const uchar4x* q1 = ((y&1) ? &f1[(y-1+2)*pitch+x] : &f0[(y-1+2)*pitch+x]);
                    const uchar4x* q2 = ((y&1) ? &f0[(y+2)*pitch+x] : &f1[(y+2)*pitch+x]);
                    const uchar4x* q3 = ((y&1) ? &f1[(y+1+2)*pitch+x] : &f0[(y+1+2)*pitch+x]);
                    const uchar4x* q4 = ((y&1) ? &f0[(y+2+2)*pitch+x] : &f1[(y+2+2)*pitch+x]);
                    int A2 = ((uint8_t*)q0)[j], B2 = ((uint8_t*)q1)[j], C2 = ((uint8_t*)q2)[j], D2 = ((uint8_t*)q3)[j], E2 = ((uint8_t*)q4)[j];
                    int cb2 = A2 + 4*C2 + E2 - 3*(B2+D2); r1_[1] += (uint64_t)(cb2 < 0 ? -cb2 : cb2);
                }
            analyze_diff_i16_dedup(r2_, f0.data() + 2*pitch, f1.data() + 2*pitch, width, height, pitch);
            if (r1_[0] != r2_[0] || r1_[1] != r2_[1]) { fail++; printf("P1 fail w=%d h=%d: %llu/%llu vs %llu/%llu\\n", width, height, (unsigned long long)r1_[0], (unsigned long long)r1_[1], (unsigned long long)r2_[0], (unsigned long long)r2_[1]); }
            cnt++;
        }
        printf("Part 1 analyze_diff dedup: %d cases checked\\n", cnt);
    }
    // ---- Part 2: analyze_noise per-frame hoist vs scalar ----
    {
        const int widths[] = { 1, 3, 5, 9, 16, 40, 90 };
        int cnt = 0;
        for (int wi = 0; wi < 7; ++wi) for (int hi = 0; hi < 3; ++hi) {
            int width = widths[wi], height = 5 + hi, pitch = width + 3;
            std::vector<uchar4x> s0((size_t)pitch * (height + 4)), s1((size_t)pitch * (height + 4)), s2((size_t)pitch * (height + 4));
            for (size_t i = 0; i < s0.size(); ++i) { uint8_t a = rnd() & 0xFF, b = rnd() & 0xFF, c = rnd() & 0xFF; s0[i] = {a,a,a,a}; s1[i] = {b,b,b,b}; s2[i] = {c,c,c,c}; }
            uint64_t ref[4] = {0,0,0,0}, got[4] = {0,0,0,0};
            cpu_analyze_noise_ref(ref, s0.data() + 2*pitch, s1.data() + 2*pitch, s2.data() + 2*pitch, width, height, pitch);
            analyze_noise_hoist(got, s0.data() + 2*pitch, s1.data() + 2*pitch, s2.data() + 2*pitch, width, height, pitch);
            if (ref[0] != got[0] || ref[1] != got[1] || ref[2] != got[2] || ref[3] != got[3]) { fail++; printf("P2 fail w=%d h=%d\\n", width, height); }
            cnt++;
        }
        printf("Part 2 analyze_noise hoist: %d cases checked\\n", cnt);
    }
    // ---- Part 3: analyze_frame lane32x4 vs scalar ----
    {
        const int nBlkXs[] = { 8, 9, 10, 15, 16, 17, 23, 31 };
        int cnt = 0;
        for (int ni = 0; ni < 8; ++ni) for (int par = 0; par < 2; ++par) for (int sh = 0; sh < 3; ++sh) {
            int nBlkX = nBlkXs[ni], nBlkY = 7, shift = sh;
            int W = (nBlkX * 4 + 16), H = nBlkY * 4 + 16, pitch = W + 13;
            std::vector<uint8_t> f0((size_t)pitch * H), f1((size_t)pitch * H);
            for (size_t i = 0; i < f0.size(); ++i) { f0[i] = (uint8_t)(rnd() & 0xFF); f1[i] = (uint8_t)(rnd() & 0xFF); }
            int fpitch = nBlkX * 2 + 4;
            std::vector<uint8_t> g1((size_t)fpitch * (nBlkY * 2 + 4)), g2(g1.size());
            scalar_analyze(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, par);
            analyze_sad_lanex4(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, par);
            if (memcmp(g1.data(), g2.data(), g1.size())) { fail++; printf("P3 fail nBlkX=%d par=%d sh=%d\\n", nBlkX, par, sh); }
            cnt++;
        }
        printf("Part 3 analyze_frame lanex4: %d cases checked\\n", cnt);
    }
    // ---- bench ----
    {
        double c1, n1, c2, n2, c3, n3;
        bench_adiff("1 cur (r027 i16)", analyze_diff_i16, &c1);
        bench_adiff("1 new (dedup)", analyze_diff_i16_dedup, &n1);
        bench_noise("2 cur (r024 sad)", analyze_noise_sad, &c2);
        bench_noise("2 new (hoist)", analyze_noise_hoist, &n2);
        bench_now("3 cur (lane32)", analyze_sad, &c3);
        bench_now("3 new (lanex4)", analyze_sad_lanex4, &n3);
        printf("1: %.2fx  2: %.2fx  3: %.2fx\\n", c1 / n1, c2 / n2, c3 / n3);
    }
    printf(fail ? "R028 FAILED\\n" : "R028 ALL PASS\\n");
    return fail ? 1 : 0;
}

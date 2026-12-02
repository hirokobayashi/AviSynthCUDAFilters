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

// ===== Part A kernel: r027 sliding-window analyze_frame =====
static inline __m256i sw_sad(__m256i a, __m256i b) { return _mm256_sad_epu8(a, b); }
static inline __m256i sw_add64(__m256i a, __m256i b) { return _mm256_add_epi64(a, b); }
static inline int sw_lane(__m256i v, int i) {
    const uint64_t q[4] = { (uint64_t)_mm256_extract_epi64(v, 0), (uint64_t)_mm256_extract_epi64(v, 1),
                            (uint64_t)_mm256_extract_epi64(v, 2), (uint64_t)_mm256_extract_epi64(v, 3) };
    return (int)(uint32_t)q[i];
}
static void analyze_frame_sw(uint8_t* flag, int fpitch, const uint8_t* f0, const uint8_t* f1, int pitch,
    int nBlkX, int nBlkY, int shift, bool parity) {
    for (int by = 0; by < nBlkY - 1; ++by) {
        int y = by * DC_OVERLAP;
        for (int pass = 0; pass < 2; ++pass) {
            int bx = pass;
            for (; bx + 6 <= nBlkX - 2; bx += 8) {
                int x0 = bx * DC_OVERLAP;
                // r027: sliding-window accumulation (L0/prev2/prev instead of F0[8]/F1[8]/I0[8])
                // posA = sad(adjacent k=2..6) + sad(L0,L7);  negA = sad(gap k=2..7)
                __m256i posA = _mm256_setzero_si256(), negA = _mm256_setzero_si256();
                __m256i posB = _mm256_setzero_si256(), negB = _mm256_setzero_si256();
                __m256i dT = _mm256_setzero_si256(), dB = _mm256_setzero_si256();
                __m256i A0 = _mm256_setzero_si256(), B0 = _mm256_setzero_si256();
                __m256i prevA = _mm256_setzero_si256(), prevB = _mm256_setzero_si256();
                __m256i prev2A = _mm256_setzero_si256(), prev2B = _mm256_setzero_si256();
                for (int k = 0; k < 8; ++k) {
                    __m256i F0k = _mm256_loadu_si256((const __m256i*)(f0 + (size_t)(y + k) * pitch + x0));
                    __m256i F1k = _mm256_loadu_si256((const __m256i*)(f1 + (size_t)(y + k) * pitch + x0));
                    __m256i Ik = (k % 2 == 0) ? (parity ? F1k : F0k) : (parity ? F0k : F1k);
                    if (k >= 2 && k <= 6) { posA = sw_add64(posA, sw_sad(prevA, F0k)); posB = sw_add64(posB, sw_sad(prevB, Ik)); }
                    if (k >= 2) { negA = sw_add64(negA, sw_sad(prev2A, F0k)); negB = sw_add64(negB, sw_sad(prev2B, Ik)); }
                    if (k == 7) { posA = sw_add64(posA, sw_sad(A0, F0k)); posB = sw_add64(posB, sw_sad(B0, Ik)); }
                    if (k & 1) dB = sw_add64(dB, sw_sad(F0k, F1k)); else dT = sw_add64(dT, sw_sad(F0k, F1k));
                    if (k == 0) { A0 = F0k; B0 = Ik; }
                    prev2A = prevA; prevA = F0k;
                    prev2B = prevB; prevB = Ik;
                }
                __m256i cA = _mm256_sub_epi64(posA, negA);
                __m256i cB = _mm256_sub_epi64(posB, negB);
                int A_bx = sw_lane(cA, 0), A_bx2 = sw_lane(cA, 1), A_bx4 = sw_lane(cA, 2), A_bx6 = sw_lane(cA, 3);
                int B_bx = sw_lane(cB, 0), B_bx2 = sw_lane(cB, 1), B_bx4 = sw_lane(cB, 2), B_bx6 = sw_lane(cB, 3);
                int T0 = sw_lane(dT, 0), T1 = sw_lane(dT, 1), T2 = sw_lane(dT, 2), T3 = sw_lane(dT, 3);
                int U0 = sw_lane(dB, 0), U1 = sw_lane(dB, 1), U2 = sw_lane(dB, 2), U3 = sw_lane(dB, 3);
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
struct I4 { int x, y, z, w; };
static inline I4 add4(I4 a, I4 b) { return { a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w }; }
static inline I4 sub4(I4 a, I4 b) { return { a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w }; }
static inline I4 sll4(I4 a, int n) { return { a.x<<n, a.y<<n, a.z<<n, a.w<<n }; }
static inline I4 abs4(I4 a) { return { abs(a.x), abs(a.y), abs(a.z), abs(a.w) }; }
static inline int hsum4(I4 a) { return a.x + a.y + a.z + a.w; }
static inline I4 to_int4(u32g g) {
    return { lane(g,0), lane(g,1), lane(g,2), lane(g,3) };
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
static void analyze_diff_hoist(uint64_t* result, const uchar4x* f0, const uchar4x* f1,
    int width, int height, int pitch) {   // r024: vector accumulators, hsum once per row
    uint64_t sum0 = 0, sum1 = 0;
    for (int y = 0; y < height; ++y) {
        const uchar4x* p0 = f0 + (y-2)*pitch, *p1 = f0 + (y-1)*pitch, *p2 = f0 + y*pitch,
                     *p3 = f0 + (y+1)*pitch, *p4 = f0 + (y+2)*pitch;
        const uchar4x* q0 = ((y&1) ? f1 + (size_t)(y-2)*pitch : p0);
        const uchar4x* q1 = ((y&1) ? f1 + (size_t)(y-1)*pitch : p1);
        const uchar4x* q2 = ((y&1) ? f1 + (size_t)(y+0)*pitch : p2);
        const uchar4x* q3 = ((y&1) ? f1 + (size_t)(y+1)*pitch : p3);
        const uchar4x* q4 = ((y&1) ? f1 + (size_t)(y+2)*pitch : p4);
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        int x = 0;
        for (; x + 2 <= width; x += 2) {
            acc0 = _mm256_add_epi32(acc0, _mm256_abs_epi32(combe256(to_int_m256(p0+x), to_int_m256(p1+x), to_int_m256(p2+x), to_int_m256(p3+x), to_int_m256(p4+x))));
            acc1 = _mm256_add_epi32(acc1, _mm256_abs_epi32(combe256(to_int_m256(q0+x), to_int_m256(q1+x), to_int_m256(q2+x), to_int_m256(q3+x), to_int_m256(q4+x))));
        }
        for (; x < width; ++x) {
            I4 a = to_int4(g_get(p0,x)), b = to_int4(g_get(p1,x)), c = to_int4(g_get(p2,x)),
               d = to_int4(g_get(p3,x)), e = to_int4(g_get(p4,x));
            I4 qa = to_int4(g_get(q0,x)), qb = to_int4(g_get(q1,x)), qc = to_int4(g_get(q2,x)),
               qd = to_int4(g_get(q3,x)), qe = to_int4(g_get(q4,x));
            I4 cb0 = sub4(add4(add4(a, sll4(c,2)), e), add4(sll4(add4(b,d),1), add4(b,d)));
            I4 cb1 = sub4(add4(add4(qa, sll4(qc,2)), qe), add4(sll4(add4(qb,qd),1), add4(qb,qd)));
            sum0 += (uint64_t)hsum4(abs4(cb0));
            sum1 += (uint64_t)hsum4(abs4(cb1));
        }
        sum0 += hsum256(acc0);
        sum1 += hsum256(acc1);
    }
    result[0] += sum0; result[1] += sum1;
}

// ===== Part C: remove_combe2 unified 32B pack =====
struct uchar2x { uint8_t x, y; };
static inline uint8_t binom_merge(uint8_t a, uint8_t b, uint8_t c) { return (uint8_t)((a + 2*b + c + 2) >> 2); }
static void remove_combe2_uni(uint8_t* dst, const uint8_t* src, int width, int height, int pitch,
    const uchar2x* combe, int c_pitch, int thcombe) {
    const __m256i v2 = _mm256_set1_epi16(2);
    for (int y = 0; y < height; ++y) {
        const uint8_t* sr = src + y * pitch;
        uint8_t* dr = dst + y * pitch;
        const uchar2x* crow = combe + (y >> 2) * c_pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            __m128i s16v = _mm_loadu_si128((const __m128i*)(crow + (x >> 2)));
            __m128i xsv = _mm_and_si128(s16v, _mm_set1_epi16(0x00FF));
            __m128i gev = _mm_cmpgt_epi16(xsv, _mm_set1_epi16((short)(thcombe - 1)));
            __m128i m8v = _mm_packs_epi16(gev, gev);
            unsigned none = 8 - (unsigned)POPCNT32((unsigned)_mm_movemask_epi8(m8v) & 0xFF);
            __m256i vb = _mm256_loadu_si256((const __m256i*)(sr + x));
            if (none == 8) { _mm256_storeu_si256((__m256i*)(dr + x), vb); continue; }
            __m256i va = _mm256_loadu_si256((const __m256i*)(sr + (x - pitch)));
            __m256i vc = _mm256_loadu_si256((const __m256i*)(sr + (x + pitch)));
            __m128i t0v = _mm_unpacklo_epi8(m8v, m8v);
            __m256i maskv = _mm256_setr_m128i(_mm_unpacklo_epi8(t0v, t0v), _mm_unpackhi_epi8(t0v, t0v));
            __m256i a16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(va));
            __m256i b16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vb));
            __m256i c16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vc));
            __m256i a16h = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(va, 1));
            __m256i b16h = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vb, 1));
            __m256i c16h = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vc, 1));
            __m256i s0 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a16, _mm256_add_epi16(_mm256_slli_epi16(b16, 1), c16)), v2), 2);
            __m256i s1 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a16h, _mm256_add_epi16(_mm256_slli_epi16(b16h, 1), c16h)), v2), 2);
            // r027: packus(s_lo, s_hi) + permute4x64(0xD8) yields the 32B output order directly
            __m256i pk = _mm256_packus_epi16(s0, s1);
            __m256i merged = _mm256_permute4x64_epi64(pk, 0xD8);
            __m256i out = _mm256_blendv_epi8(vb, merged, maskv);
            _mm256_storeu_si256((__m256i*)(dr + x), out);
        }
        for (; x < width; ++x) {
            int score = crow[x >> 2].x;
            dr[x] = (score >= thcombe) ? binom_merge(sr[x - pitch], sr[x], sr[x + pitch]) : sr[x];
        }
    }
}

// ===== reference: cpu_remove_combe2 scalar =====
static void remove_combe2_ref(uint8_t* dst, const uint8_t* src, int width, int height, int pitch,
    const uchar2x* combe2, int c_pitch, int thcombe) {
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            int score = combe2[(x >> 2) + (y >> 2) * c_pitch].x;
            dst[x + y * pitch] = (score >= thcombe) ? binom_merge(src[x + (y - 1) * pitch], src[x + y * pitch], src[x + (y + 1) * pitch]) : src[x + y * pitch];
        }
}
// r024-form remove_combe2 (split packs) for bench comparison
static void remove_combe2_split(uint8_t* dst, const uint8_t* src, int width, int height, int pitch,
    const uchar2x* combe, int c_pitch, int thcombe) {
    const __m256i v2 = _mm256_set1_epi16(2);
    for (int y = 0; y < height; ++y) {
        const uint8_t* sr = src + y * pitch;
        uint8_t* dr = dst + y * pitch;
        const uchar2x* crow = combe + (y >> 2) * c_pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            __m128i s16v = _mm_loadu_si128((const __m128i*)(crow + (x >> 2)));
            __m128i xsv = _mm_and_si128(s16v, _mm_set1_epi16(0x00FF));
            __m128i gev = _mm_cmpgt_epi16(xsv, _mm_set1_epi16((short)(thcombe - 1)));
            __m128i m8v = _mm_packs_epi16(gev, gev);
            unsigned none = 8 - (unsigned)POPCNT32((unsigned)_mm_movemask_epi8(m8v) & 0xFF);
            __m256i vb = _mm256_loadu_si256((const __m256i*)(sr + x));
            if (none == 8) { _mm256_storeu_si256((__m256i*)(dr + x), vb); continue; }
            __m256i va = _mm256_loadu_si256((const __m256i*)(sr + (x - pitch)));
            __m256i vc = _mm256_loadu_si256((const __m256i*)(sr + (x + pitch)));
            __m128i t0v = _mm_unpacklo_epi8(m8v, m8v);
            __m256i maskv = _mm256_setr_m128i(_mm_unpacklo_epi8(t0v, t0v), _mm_unpackhi_epi8(t0v, t0v));
            __m256i a16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(va));
            __m256i b16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vb));
            __m256i c16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vc));
            __m256i a16h = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(va, 1));
            __m256i b16h = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vb, 1));
            __m256i c16h = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vc, 1));
            __m256i s0 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a16, _mm256_add_epi16(_mm256_slli_epi16(b16, 1), c16)), v2), 2);
            __m256i s1 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(a16h, _mm256_add_epi16(_mm256_slli_epi16(b16h, 1), c16h)), v2), 2);
            __m256i pk0 = _mm256_packus_epi16(s0, _mm256_setzero_si256());
            __m128i f0 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(pk0, 0xD8));
            __m256i pk1 = _mm256_packus_epi16(s1, _mm256_setzero_si256());
            __m128i f1 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(pk1, 0xD8));
            __m256i merged = _mm256_set_m128i(f1, f0);
            __m256i out = _mm256_blendv_epi8(vb, merged, maskv);
            _mm256_storeu_si256((__m256i*)(dr + x), out);
        }
        for (; x < width; ++x) {
            int score = crow[x >> 2].x;
            dr[x] = (score >= thcombe) ? binom_merge(sr[x - pitch], sr[x], sr[x + pitch]) : sr[x];
        }
    }
}

// ===== bench: r024 (current) vs r027 (new) =====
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
static void bench_rc2(const char* name, void(*fn)(uint8_t*, const uint8_t*, int, int, int, const uchar2x*, int, int), double* out) {
    int width = 1920, height = 1080, pitch = width + 64;
    int c_pitch = width / 4 + 8;
    std::vector<uint8_t> src((size_t)pitch * (height + 2)), dst((size_t)pitch * (height + 2));
    std::vector<uchar2x> combe2((size_t)c_pitch * (height / 4 + 2));
    for (size_t i = 0; i < src.size(); ++i) src[i] = rnd() & 0xFF;
    for (size_t i = 0; i < combe2.size(); ++i) combe2[i] = uchar2x{ (uint8_t)(rnd() & 0xFF), (uint8_t)(rnd() & 0xFF) };
    int th = 128;
    fn(dst.data() + pitch, src.data() + pitch, width, height, pitch, combe2.data(), c_pitch, th);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 10; ++r) fn(dst.data() + pitch, src.data() + pitch, width, height, pitch, combe2.data(), c_pitch, th);
    auto t1 = std::chrono::steady_clock::now();
    *out = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;
    printf("%s: %.3f ms\\n", name, *out);
}

int main() {
    int fail = 0;
    // ---- Part A: sliding-window analyze_frame vs scalar_analyze ----
    {
        const int nBlkXs[] = { 8, 9, 10, 15, 16, 17, 23, 31 };
        int acnt = 0;
        for (int ni = 0; ni < 8; ++ni) for (int par = 0; par < 2; ++par) for (int sh = 0; sh < 3; ++sh) {
            int nBlkX = nBlkXs[ni], nBlkY = 7, shift = sh;
            int W = (nBlkX * 4 + 16), H = nBlkY * 4 + 16, pitch = W + 13;
            std::vector<uint8_t> f0((size_t)pitch * H), f1((size_t)pitch * H);
            for (size_t i = 0; i < f0.size(); ++i) { f0[i] = (uint8_t)(rnd() & 0xFF); f1[i] = (uint8_t)(rnd() & 0xFF); }
            int fpitch = nBlkX * 2 + 4;
            std::vector<uint8_t> g1((size_t)fpitch * (nBlkY * 2 + 4)), g2(g1.size());
            scalar_analyze(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, par);
            analyze_frame_sw(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, par);
            if (memcmp(g1.data(), g2.data(), g1.size())) { fail++; printf("A fail nBlkX=%d par=%d sh=%d\n", nBlkX, par, sh); }
            acnt++;
        }
        printf("Part A sliding analyze_frame: %d cases %s\n", acnt, "checked");
    }
    // ---- Part B: analyze_diff i16 vs scalar ----
    {
        const int widths[] = { 1, 3, 5, 8, 9, 16, 21, 40 };
        int bcnt = 0;
        for (int wi = 0; wi < 8; ++wi) for (int hi = 0; hi < 3; ++hi) {
            int width = widths[wi], height = 5 + hi, pitch = width + 3;
            std::vector<uchar4x> f0((size_t)pitch * (height + 4)), f1((size_t)pitch * (height + 4));
            for (size_t i = 0; i < f0.size(); ++i) { uint8_t r1 = rnd()&0xFF, r2 = rnd()&0xFF; f0[i] = {r1,r1,r1,r1}; f1[i] = {r2,r2,r2,r2}; }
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
            analyze_diff_i16(r2_, f0.data() + 2*pitch, f1.data() + 2*pitch, width, height, pitch);
            if (r1_[0] != r2_[0] || r1_[1] != r2_[1]) { fail++; printf("B fail w=%d h=%d: %llu/%llu vs %llu/%llu\n", width, height, (unsigned long long)r1_[0], (unsigned long long)r1_[1], (unsigned long long)r2_[0], (unsigned long long)r2_[1]); }
            bcnt++;
        }
        printf("Part B analyze_diff i16: %d cases checked\n", bcnt);
    }
    // ---- Part C: remove_combe2 unified vs scalar ----
    {
        const int widths[] = { 1, 15, 31, 32, 33, 64, 100 };
        int ccnt = 0;
        for (int wi = 0; wi < 7; ++wi) for (int th = 0; th < 3; ++th) {
            int width = widths[wi], height = 12, pitch = width + 5;
            int c_pitch = width / 4 + 2;
            std::vector<uint8_t> src((size_t)pitch * (height + 2));
            std::vector<uchar2x> combe2((size_t)c_pitch * (height / 4 + 2));
            for (size_t i = 0; i < src.size(); ++i) src[i] = rnd() & 0xFF;
            for (size_t i = 0; i < combe2.size(); ++i) combe2[i] = uchar2x{ (uint8_t)(rnd() & 0xFF), (uint8_t)(rnd() & 0xFF) };
            int thcombe = th == 0 ? 10 : th == 1 ? 100 : 200;
            std::vector<uint8_t> d1(src.size()), d2(src.size());
            remove_combe2_ref(d1.data() + pitch, src.data() + pitch, width, height, pitch, combe2.data(), c_pitch, thcombe);
            remove_combe2_uni(d2.data() + pitch, src.data() + pitch, width, height, pitch, combe2.data(), c_pitch, thcombe);
            if (memcmp(d1.data(), d2.data(), d1.size())) {
                fail++;
                for (size_t i = 0; i < d1.size(); ++i) if (d1[i] != d2[i]) {
                    printf("C D w=%d th=%d at byte %zu (x=%zu y=%zu): ref=%d got=%d\n", width, thcombe, i, i % (size_t)pitch, i / (size_t)pitch, d1[i], d2[i]);
                    break;
                }
            }
            ccnt++;
        }
        printf("Part C remove_combe2 unified: %d cases checked\n", ccnt);
    }
    // ---- bench: current (r024) vs new (r027) ----
    {
        double c1, n1, c2, n2, c3, n3;
        bench_now("A cur (SAD F0[8])", analyze_sad, &c1);
        bench_now("A new (sliding)", analyze_frame_sw, &n1);
        bench_adiff("B cur (hoist i32)", analyze_diff_hoist, &c2);
        bench_adiff("B new (i16 madd)", analyze_diff_i16, &n2);
        bench_rc2("C cur (split pack)", remove_combe2_split, &c3);
        bench_rc2("C new (unified pack)", remove_combe2_uni, &n3);
        printf("A: %.2fx  B: %.2fx  C: %.2fx\n", c1 / n1, c2 / n2, c3 / n3);
    }
    printf(fail ? "R027 FAILED\n" : "R027 ALL PASS\n");
    return fail ? 1 : 0;
}

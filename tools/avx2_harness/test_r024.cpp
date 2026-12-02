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
#include <immintrin.h>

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
// Part A kernel: r024 SAD analyze_frame
// combe lane = pos - neg where pos = sad(+terms), neg = sad(-terms).
// 4 qword lanes of one 32-byte iteration = blocks bx, bx+2, bx+4, bx+6.
// ============================================================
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
    int nBlkX, int nBlkY, int shift, int parity) {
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

// ============================================================
// Part B: analyze_noise — scalar reference (verbatim) + SAD kernel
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

// ============================================================
// Part C: analyze_diff — scalar reference + hsum-hoisted kernel
// combe = |a + 4c + e - 3(b+d)| summed over frame, two parity sums.
// ============================================================
struct I4 { int x, y, z, w; };
static inline I4 add4(I4 a, I4 b) { return { a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w }; }
static inline I4 sub4(I4 a, I4 b) { return { a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w }; }
static inline I4 sll4(I4 a, int n) { return { a.x<<n, a.y<<n, a.z<<n, a.w<<n }; }
static inline I4 abs4(I4 a) { return { abs(a.x), abs(a.y), abs(a.z), abs(a.w) }; }
static inline int hsum4(I4 a) { return a.x + a.y + a.z + a.w; }
static inline I4 to_int4(u32g g) {
    return { lane(g,0), lane(g,1), lane(g,2), lane(g,3) };
}

static void analyze_diff_ref(uint64_t* result, const uchar4x* f0, const uchar4x* f1,
    int width, int height, int pitch) {
    uint64_t sum0 = 0, sum1 = 0;
    for (int y = 0; y < height; ++y) {
        const uchar4x* p0 = f0 + (y - 2) * pitch;
        const uchar4x* p1 = f0 + (y - 1) * pitch;
        const uchar4x* p2 = f0 + (y + 0) * pitch;
        const uchar4x* p3 = f0 + (y + 1) * pitch;
        const uchar4x* p4 = f0 + (y + 2) * pitch;
        const uchar4x* q0 = ((y & 1) ? f1 + (size_t)(y - 2) * pitch : p0);
        const uchar4x* q1 = ((y & 1) ? f1 + (size_t)(y - 1) * pitch : p1);
        const uchar4x* q2 = ((y & 1) ? f1 + (size_t)(y + 0) * pitch : p2);
        const uchar4x* q3 = ((y & 1) ? f1 + (size_t)(y + 1) * pitch : p3);
        const uchar4x* q4 = ((y & 1) ? f1 + (size_t)(y + 2) * pitch : p4);
        for (int x = 0; x < width; ++x) {
            // combe = a + 4c + e - 3*(b + d), abs, per 4-byte lane
            I4 a0 = to_int4(g_get(p0, x)), b0 = to_int4(g_get(p1, x)), c0 = to_int4(g_get(p2, x)),
               d0 = to_int4(g_get(p3, x)), e0 = to_int4(g_get(p4, x));
            I4 qa = to_int4(g_get(q0, x)), qb = to_int4(g_get(q1, x)), qc = to_int4(g_get(q2, x)),
               qd = to_int4(g_get(q3, x)), qe = to_int4(g_get(q4, x));
            I4 cb0 = sub4(add4(add4(a0, sll4(c0, 2)), e0), add4(sll4(add4(b0, d0), 1), add4(b0, d0)));
            I4 cb1 = sub4(add4(add4(qa, sll4(qc, 2)), qe), add4(sll4(add4(qb, qd), 1), add4(qb, qd)));
            sum0 += (uint64_t)hsum4(abs4(cb0));
            sum1 += (uint64_t)hsum4(abs4(cb1));
        }
    }
    result[0] += sum0; result[1] += sum1;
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
static void analyze_diff_cur(uint64_t* result, const uchar4x* f0, const uchar4x* f1,
    int width, int height, int pitch) {   // r015 form: hsum per 2 groups
    uint64_t sum0 = 0, sum1 = 0;
    for (int y = 0; y < height; ++y) {
        const uchar4x* p0 = f0 + (y-2)*pitch, *p1 = f0 + (y-1)*pitch, *p2 = f0 + y*pitch,
                     *p3 = f0 + (y+1)*pitch, *p4 = f0 + (y+2)*pitch;
        const uchar4x* q0 = ((y&1) ? f1 + (size_t)(y-2)*pitch : p0);
        const uchar4x* q1 = ((y&1) ? f1 + (size_t)(y-1)*pitch : p1);
        const uchar4x* q2 = ((y&1) ? f1 + (size_t)(y+0)*pitch : p2);
        const uchar4x* q3 = ((y&1) ? f1 + (size_t)(y+1)*pitch : p3);
        const uchar4x* q4 = ((y&1) ? f1 + (size_t)(y+2)*pitch : p4);
        int x = 0;
        for (; x + 2 <= width; x += 2) {
            sum0 += hsum256(_mm256_abs_epi32(combe256(to_int_m256(p0+x), to_int_m256(p1+x), to_int_m256(p2+x), to_int_m256(p3+x), to_int_m256(p4+x))));
            sum1 += hsum256(_mm256_abs_epi32(combe256(to_int_m256(q0+x), to_int_m256(q1+x), to_int_m256(q2+x), to_int_m256(q3+x), to_int_m256(q4+x))));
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
    }
    result[0] += sum0; result[1] += sum1;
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

// ============================================================
// Part D: calc_combe — r023 (clamped) vs r024 (clampless)
// ============================================================
static void calc_combe_r023(uchar4x* dst, const uchar4x* src, int width, int height, int pitch) {
    const __m128i v0 = _mm_setzero_si128(), v255 = _mm_set1_epi16(255);
    for (int y = 0; y < height; ++y) {
        const uint8_t* rm2 = (const uint8_t*)(src + (y-2)*pitch);
        const uint8_t* rm1 = (const uint8_t*)(src + (y-1)*pitch);
        const uint8_t* r0  = (const uint8_t*)(src + y*pitch);
        const uint8_t* rp1 = (const uint8_t*)(src + (y+1)*pitch);
        const uint8_t* rp2 = (const uint8_t*)(src + (y+2)*pitch);
        uint8_t* dr = (uint8_t*)(dst + y*pitch);
        int x = 0;
        for (; x + 4 <= width; x += 4) {
            __m128i a = _mm_loadu_si128((const __m128i*)(rm2 + x*4));
            __m128i b = _mm_loadu_si128((const __m128i*)(rm1 + x*4));
            __m128i c = _mm_loadu_si128((const __m128i*)(r0 + x*4));
            __m128i d = _mm_loadu_si128((const __m128i*)(rp1 + x*4));
            __m128i e = _mm_loadu_si128((const __m128i*)(rp2 + x*4));
            __m128i aL = _mm_cvtepu8_epi16(a), aH = _mm_cvtepu8_epi16(_mm_srli_si128(a, 8));
            __m128i bL = _mm_cvtepu8_epi16(b), bH = _mm_cvtepu8_epi16(_mm_srli_si128(b, 8));
            __m128i cL = _mm_cvtepu8_epi16(c), cH = _mm_cvtepu8_epi16(_mm_srli_si128(c, 8));
            __m128i dL = _mm_cvtepu8_epi16(d), dH = _mm_cvtepu8_epi16(_mm_srli_si128(d, 8));
            __m128i eL = _mm_cvtepu8_epi16(e), eH = _mm_cvtepu8_epi16(_mm_srli_si128(e, 8));
            __m128i bdL = _mm_add_epi16(bL, dL), bdH = _mm_add_epi16(bH, dH);
            __m128i cbL = _mm_sub_epi16(_mm_add_epi16(_mm_add_epi16(aL, _mm_slli_epi16(cL,2)), eL), _mm_add_epi16(bdL, _mm_slli_epi16(bdL,1)));
            __m128i cbH = _mm_sub_epi16(_mm_add_epi16(_mm_add_epi16(aH, _mm_slli_epi16(cH,2)), eH), _mm_add_epi16(bdH, _mm_slli_epi16(bdH,1)));
            __m128i sL = _mm_srai_epi16(cbL, 15), sH = _mm_srai_epi16(cbH, 15);
            __m128i absL = _mm_sub_epi16(_mm_xor_si128(cbL, sL), sL);
            __m128i absH = _mm_sub_epi16(_mm_xor_si128(cbH, sH), sH);
            __m128i tmpL = _mm_min_epi16(_mm_max_epi16(_mm_srai_epi16(absL, 2), v0), v255);
            __m128i tmpH = _mm_min_epi16(_mm_max_epi16(_mm_srai_epi16(absH, 2), v0), v255);
            _mm_storel_epi64((__m128i*)(dr + x*4), _mm_packus_epi16(tmpL, v0));
            _mm_storel_epi64((__m128i*)(dr + x*4 + 8), _mm_packus_epi16(tmpH, v0));
        }
        for (; x < width; ++x) {
            I4 a = to_int4(g_get((const uchar4x*)(rm2), x)), b = to_int4(g_get((const uchar4x*)(rm1), x)),
               c = to_int4(g_get((const uchar4x*)(r0), x)), d = to_int4(g_get((const uchar4x*)(rp1), x)),
               e = to_int4(g_get((const uchar4x*)(rp2), x));
            I4 cb = sub4(add4(add4(a, sll4(c,2)), e), add4(sll4(add4(b,d),1), add4(b,d)));
            I4 ab = abs4(cb);
            I4 t = { ab.x>>2, ab.y>>2, ab.z>>2, ab.w>>2 };
            ((u32g*)dr)[x] = g_make(clamp255(t.x), clamp255(t.y), clamp255(t.z), clamp255(t.w));
        }
    }
}
static void calc_combe_r024(uchar4x* dst, const uchar4x* src, int width, int height, int pitch) {
    // clampless: abs >= 0 and packus saturates to [0,255] — min/max provably dead
    const __m128i v0 = _mm_setzero_si128();
    for (int y = 0; y < height; ++y) {
        const uint8_t* rm2 = (const uint8_t*)(src + (y-2)*pitch);
        const uint8_t* rm1 = (const uint8_t*)(src + (y-1)*pitch);
        const uint8_t* r0  = (const uint8_t*)(src + y*pitch);
        const uint8_t* rp1 = (const uint8_t*)(src + (y+1)*pitch);
        const uint8_t* rp2 = (const uint8_t*)(src + (y+2)*pitch);
        uint8_t* dr = (uint8_t*)(dst + y*pitch);
        int x = 0;
        for (; x + 4 <= width; x += 4) {
            __m128i a = _mm_loadu_si128((const __m128i*)(rm2 + x*4));
            __m128i b = _mm_loadu_si128((const __m128i*)(rm1 + x*4));
            __m128i c = _mm_loadu_si128((const __m128i*)(r0 + x*4));
            __m128i d = _mm_loadu_si128((const __m128i*)(rp1 + x*4));
            __m128i e = _mm_loadu_si128((const __m128i*)(rp2 + x*4));
            __m128i aL = _mm_cvtepu8_epi16(a), aH = _mm_cvtepu8_epi16(_mm_srli_si128(a, 8));
            __m128i bL = _mm_cvtepu8_epi16(b), bH = _mm_cvtepu8_epi16(_mm_srli_si128(b, 8));
            __m128i cL = _mm_cvtepu8_epi16(c), cH = _mm_cvtepu8_epi16(_mm_srli_si128(c, 8));
            __m128i dL = _mm_cvtepu8_epi16(d), dH = _mm_cvtepu8_epi16(_mm_srli_si128(d, 8));
            __m128i eL = _mm_cvtepu8_epi16(e), eH = _mm_cvtepu8_epi16(_mm_srli_si128(e, 8));
            __m128i bdL = _mm_add_epi16(bL, dL), bdH = _mm_add_epi16(bH, dH);
            __m128i cbL = _mm_sub_epi16(_mm_add_epi16(_mm_add_epi16(aL, _mm_slli_epi16(cL,2)), eL), _mm_add_epi16(bdL, _mm_slli_epi16(bdL,1)));
            __m128i cbH = _mm_sub_epi16(_mm_add_epi16(_mm_add_epi16(aH, _mm_slli_epi16(cH,2)), eH), _mm_add_epi16(bdH, _mm_slli_epi16(bdH,1)));
            __m128i sL = _mm_srai_epi16(cbL, 15), sH = _mm_srai_epi16(cbH, 15);
            __m128i absL = _mm_sub_epi16(_mm_xor_si128(cbL, sL), sL);
            __m128i absH = _mm_sub_epi16(_mm_xor_si128(cbH, sH), sH);
            _mm_storel_epi64((__m128i*)(dr + x*4), _mm_packus_epi16(_mm_srai_epi16(absL, 2), v0));
            _mm_storel_epi64((__m128i*)(dr + x*4 + 8), _mm_packus_epi16(_mm_srai_epi16(absH, 2), v0));
        }
        for (; x < width; ++x) {
            I4 a = to_int4(g_get((const uchar4x*)(rm2), x)), b = to_int4(g_get((const uchar4x*)(rm1), x)),
               c = to_int4(g_get((const uchar4x*)(r0), x)), d = to_int4(g_get((const uchar4x*)(rp1), x)),
               e = to_int4(g_get((const uchar4x*)(rp2), x));
            I4 cb = sub4(add4(add4(a, sll4(c,2)), e), add4(sll4(add4(b,d),1), add4(b,d)));
            I4 ab = abs4(cb);
            I4 t = { ab.x>>2, ab.y>>2, ab.z>>2, ab.w>>2 };
            ((u32g*)dr)[x] = g_make(clamp255(t.x), clamp255(t.y), clamp255(t.z), clamp255(t.w));
        }
    }
}

// ============================================================
// Part E: apply_uvcoefs_420 — and/srli (r022) vs maddubs (r024)
// ============================================================
static void uvcoefs_cur(const uint8_t* fY, uint8_t* fU, uint8_t* fV,
    int widthUV, int heightUV, int pitchY, int pitchUV) {
    const __m256i v2 = _mm256_set1_epi16(2);
    const __m256i v00ff = _mm256_set1_epi16(0x00FF);
    for (int y = 0; y < heightUV; ++y) {
        const uint8_t* r0 = fY + (2*y+0)*pitchY;
        const uint8_t* r1 = fY + (2*y+1)*pitchY;
        uint8_t* ru = fU + y*pitchUV;
        uint8_t* rv = fV + y*pitchUV;
        int x = 0;
        for (; x + 16 <= widthUV; x += 16) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + 2*x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + 2*x));
            __m256i s0 = _mm256_add_epi16(_mm256_and_si256(a, v00ff), _mm256_srli_epi16(a, 8));
            __m256i s1 = _mm256_add_epi16(_mm256_and_si256(b, v00ff), _mm256_srli_epi16(b, 8));
            __m256i t = _mm256_add_epi16(_mm256_add_epi16(s0, s1), v2);
            t = _mm256_srli_epi16(t, 2);
            __m128i out8 = _mm_packus_epi16(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
            _mm_storeu_si128((__m128i*)(ru + x), out8);
            _mm_storeu_si128((__m128i*)(rv + x), out8);
        }
        for (; x < widthUV; ++x) {
            int v = r0[2*x] + r0[2*x+1] + r1[2*x] + r1[2*x+1];
            ru[x] = rv[x] = (uint8_t)((v + 2) >> 2);
        }
    }
}
static void uvcoefs_madd(const uint8_t* fY, uint8_t* fU, uint8_t* fV,
    int widthUV, int heightUV, int pitchY, int pitchUV) {
    // maddubs(ones, data): pair sums <= 510, no saturation — exact
    const __m256i v2 = _mm256_set1_epi16(2);
    const __m256i ones = _mm256_set1_epi8(1);
    for (int y = 0; y < heightUV; ++y) {
        const uint8_t* r0 = fY + (2*y+0)*pitchY;
        const uint8_t* r1 = fY + (2*y+1)*pitchY;
        uint8_t* ru = fU + y*pitchUV;
        uint8_t* rv = fV + y*pitchUV;
        int x = 0;
        for (; x + 16 <= widthUV; x += 16) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + 2*x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + 2*x));
            __m256i s0 = _mm256_maddubs_epi16(a, ones);
            __m256i s1 = _mm256_maddubs_epi16(b, ones);
            __m256i t = _mm256_add_epi16(_mm256_add_epi16(s0, s1), v2);
            t = _mm256_srli_epi16(t, 2);
            __m128i out8 = _mm_packus_epi16(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
            _mm_storeu_si128((__m128i*)(ru + x), out8);
            _mm_storeu_si128((__m128i*)(rv + x), out8);
        }
        for (; x < widthUV; ++x) {
            int v = r0[2*x] + r0[2*x+1] + r1[2*x] + r1[2*x+1];
            ru[x] = rv[x] = (uint8_t)((v + 2) >> 2);
        }
    }
}

// ============================================================
// Part F: pack idiom — unpacklo (cur) vs permute4x64 0xD8 (r024)
// ============================================================
static inline __m128i pack_cur(__m256i s) {
    __m256i pk = _mm256_packus_epi16(s, s);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
}
static inline __m128i pack_new(__m256i s) {
    __m256i pk = _mm256_packus_epi16(s, _mm256_setzero_si256());
    return _mm256_castsi256_si128(_mm256_permute4x64_epi64(pk, 0xD8));
}
#include <vector>

// ============================================================
// main: functional tests + bench
// ============================================================
int main(int argc, char** argv) {
    bool bench = (argc > 1 && strcmp(argv[1], "bench") == 0);
    printf("test_r024: %s\n", bench ? "BENCH" : "FUNCTIONAL");

    // ---- Part A: analyze_frame SAD ----
    {
        int bad = 0; long long cases = 0;
        const int widths[] = { 8, 9, 10, 15, 16, 17, 23, 31, 32 };
        for (int wi = 0; wi < 9; ++wi) {
            int nBlkX = widths[wi], nBlkY = 6;
            int pitch = nBlkX * 4 + 16, fpitch = 64;
            int fh = nBlkY * 4 + 16;
            std::vector<uint8_t> f0((size_t)pitch * (fh + 16), 0), f1(f0.size(), 0);
            std::vector<uint8_t> ref((size_t)fpitch * (fh + 16), 0x77), out(ref.size(), 0x77);
            for (int pat = 0; pat < 3; ++pat) {
                for (auto& v : f0) v = (pat == 0) ? 0 : (pat == 1) ? 255 : (uint8_t)(rnd() & 0xFF);
                for (auto& v : f1) v = (pat == 0) ? 128 : (pat == 1) ? 0 : (uint8_t)(rnd() & 0xFF);
                for (int shift = 0; shift < 4; shift += 3) {
                    for (int parity = 0; parity < 2; ++parity) {
                        memset(ref.data(), 0x77, ref.size());
                        memset(out.data(), 0x77, out.size());
                        scalar_analyze(ref.data(), fpitch, f0.data() + 8 * pitch, f1.data() + 8 * pitch, pitch, nBlkX, nBlkY, shift, parity);
                        analyze_sad(out.data(), fpitch, f0.data() + 8 * pitch, f1.data() + 8 * pitch, pitch, nBlkX, nBlkY, shift, parity);
                        if (memcmp(ref.data(), out.data(), ref.size()) != 0) {
                            ++bad;
                            if (bad <= 3) printf("    A FAIL nBlkX=%d pat=%d shift=%d par=%d\n", nBlkX, pat, shift, parity);
                        }
                        ++cases;
                    }
                }
            }
        }
        report("A analyze_frame SAD", cases, bad);
    }

    // ---- Part B: analyze_noise SAD ----
    {
        int bad = 0; long long cases = 0;
        const int widths[] = { 4, 5, 8, 12, 16, 31, 32, 48, 64 };
        for (int wi = 0; wi < 9; ++wi) {
            int width = widths[wi], height = 12, pitch = width + 4;
            for (int pat = 0; pat < 3; ++pat) {
                std::vector<uchar4x> s0((size_t)pitch * (height + 8)), s1(s0.size()), s2(s0.size());
                for (size_t i = 0; i < s0.size(); ++i) {
                    uint8_t r0 = (pat == 0) ? 0 : (pat == 1) ? 255 : (uint8_t)(rnd() & 0xFF);
                    uint8_t r1 = (pat == 0) ? 128 : (pat == 1) ? 0 : (uint8_t)(rnd() & 0xFF);
                    uint8_t r2 = (pat == 0) ? 255 : (pat == 1) ? 128 : (uint8_t)(rnd() & 0xFF);
                    s0[i] = { r0, r0, r0, r0 }; s1[i] = { r1, r1, r1, r1 }; s2[i] = { r2, r2, r2, r2 };
                }
                uint64_t r1v[4] = { 1, 2, 3, 4 }, r2v[4] = { 1, 2, 3, 4 };
                cpu_analyze_noise_ref(r1v, s0.data() + 2 * pitch, s1.data() + 2 * pitch, s2.data() + 2 * pitch, width, height, pitch);
                analyze_noise_sad(r2v, s0.data() + 2 * pitch, s1.data() + 2 * pitch, s2.data() + 2 * pitch, width, height, pitch);
                for (int k = 0; k < 4; ++k)
                    if (r1v[k] != r2v[k]) { ++bad; if (bad <= 3) printf("    B FAIL w=%d pat=%d acc%d: %llu vs %llu\n", width, pat, k, (unsigned long long)r1v[k], (unsigned long long)r2v[k]); }
                ++cases;
            }
        }
        report("B analyze_noise SAD", cases, bad);
    }

    // ---- Part C: analyze_diff hoist ----
    {
        int bad = 0; long long cases = 0;
        const int widths[] = { 4, 5, 8, 12, 16, 31, 32, 48, 64 };
        for (int wi = 0; wi < 9; ++wi) {
            int width = widths[wi], height = 12, pitch = width + 4;
            for (int pat = 0; pat < 3; ++pat) {
                std::vector<uchar4x> fa((size_t)pitch * (height + 8)), fb(fa.size());
                for (size_t i = 0; i < fa.size(); ++i) {
                    uint8_t r0 = (pat == 0) ? 0 : (pat == 1) ? 255 : (uint8_t)(rnd() & 0xFF);
                    uint8_t r1 = (pat == 0) ? 128 : (pat == 1) ? 0 : (uint8_t)(rnd() & 0xFF);
                    fa[i] = { r0, r0, r0, r0 }; fb[i] = { r1, r1, r1, r1 };
                }
                uint64_t rc[2] = { 100, 200 }, rh[2] = { 100, 200 }, rr[2] = { 100, 200 };
                const uchar4x* base = fa.data() + 2 * pitch;
                const uchar4x* baseb = fb.data() + 2 * pitch;
                analyze_diff_cur(rc, base, baseb, width, height, pitch);
                analyze_diff_hoist(rh, base, baseb, width, height, pitch);
                analyze_diff_ref(rr, base, baseb, width, height, pitch);
                for (int k = 0; k < 2; ++k)
                    if (rc[k] != rr[k] || rh[k] != rr[k]) { ++bad; if (bad <= 3) printf("    C FAIL w=%d pat=%d k%d: cur=%llu hoist=%llu ref=%llu\n", width, pat, k, (unsigned long long)rc[k], (unsigned long long)rh[k], (unsigned long long)rr[k]); }
                ++cases;
            }
        }
        report("C analyze_diff hoist", cases, bad);
    }

    // ---- Part D: calc_combe clampless (r024 vs r023 bit-exact) ----
    {
        int bad = 0; long long cases = 0;
        const int widths[] = { 4, 5, 8, 12, 16, 31, 32, 48, 64 };
        for (int wi = 0; wi < 9; ++wi) {
            int width = widths[wi], height = 12, pitch = width + 4;
            for (int pat = 0; pat < 4; ++pat) {
                std::vector<uchar4x> src((size_t)pitch * (height + 4));
                for (size_t i = 0; i < src.size(); ++i) {
                    uint8_t r = (pat == 0) ? 0 : (pat == 1) ? 255 : (pat == 3) ? (uint8_t)((i * 37) & 0xFF) : (uint8_t)(rnd() & 0xFF);
                    src[i] = { r, r, r, r };
                }
                std::vector<uchar4x> d1(src.size()), d2(src.size());
                calc_combe_r023(d1.data() + 2 * pitch, src.data() + 2 * pitch, width, height, pitch);
                calc_combe_r024(d2.data() + 2 * pitch, src.data() + 2 * pitch, width, height, pitch);
                if (memcmp(d1.data(), d2.data(), d1.size() * 4) != 0) {
                    ++bad;
                    if (bad <= 3)
                        for (size_t i = 0; i < d1.size(); ++i)
                            if (memcmp(&d1[i], &d2[i], 4) != 0) { printf("    D FAIL w=%d pat=%d at %zu: %08x vs %08x\n", width, pat, i, g_get(d1.data(), i), g_get(d2.data(), i)); break; }
                }
                ++cases;
            }
        }
        report("D calc_combe clampless", cases, bad);
    }

    // ---- Part E: uvcoefs maddubs ----
    {
        int bad = 0; long long cases = 0;
        const int wuvs[] = { 4, 5, 8, 16, 17, 31, 32 };
        for (int wi = 0; wi < 7; ++wi) {
            int wuv = wuvs[wi], huv = 6;
            int pitchY = wuv * 2 + 16, pitchUV = wuv + 8;
            for (int pat = 0; pat < 3; ++pat) {
                std::vector<uint8_t> fY((size_t)pitchY * (huv * 2 + 4));
                for (auto& v : fY) v = (pat == 0) ? 0 : (pat == 1) ? 255 : (uint8_t)(rnd() & 0xFF);
                std::vector<uint8_t> u1((size_t)pitchUV * huv, 0xEE), v1(u1.size(), 0xEE), u2(u1), v2(u1);
                uvcoefs_cur(fY.data(), u1.data(), v1.data(), wuv, huv, pitchY, pitchUV);
                uvcoefs_madd(fY.data(), u2.data(), v2.data(), wuv, huv, pitchY, pitchUV);
                if (u1 != u2 || v1 != v2) { ++bad; if (bad <= 3) printf("    E FAIL wuv=%d pat=%d\n", wuv, pat); }
                ++cases;
            }
        }
        report("E uvcoefs maddubs", cases, bad);
    }

    // ---- Part F: pack idiom equivalence ----
    {
        int bad = 0; long long cases = 0;
        for (int t = 0; t < 20000; ++t) {
            __m256i s;
            uint16_t tmp[16];
            for (int i = 0; i < 16; ++i) tmp[i] = (uint16_t)(rnd() & 0xFFFF);
            memcpy(&s, tmp, sizeof(s));
            __m128i a = pack_cur(s), b = pack_new(s);
            if (memcmp(&a, &b, sizeof(a)) != 0) { ++bad; if (bad <= 3) printf("    F pack mismatch t=%d\n", t); }
            ++cases;
        }
        report("F pack_idiom cur==new", cases, bad);
    }

    if (!bench) {
        printf("%s (failures=%d)\n", g_fail ? "SOME TESTS FAILED" : "ALL TESTS PASSED", g_fail);
        return g_fail ? 1 : 0;
    }

    // ================= bench =================
    printf("\n--- bench (1440x1080 scale, ms/frame) ---\n");
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    {
        int W = 1440, H = 1080, pitch = W + 64;
        std::vector<uint8_t> f0((size_t)pitch * (H + 16)), f1(f0.size());
        for (auto& v : f0) v = (uint8_t)(rnd() & 0xFF);
        for (auto& v : f1) v = (uint8_t)(rnd() & 0xFF);
        int nBlkX = W / 4, nBlkY = H / 4, fpitch = (nBlkX + 2) * 2 + 64;
        std::vector<uint8_t> fl((size_t)fpitch * (nBlkY * 2 + 64));
        int iters = 20;
        auto t0 = clk::now();
        for (int i = 0; i < iters; ++i) analyze_sad(fl.data(), fpitch, f0.data() + 8 * pitch, f1.data() + 8 * pitch, pitch, nBlkX, nBlkY, 0, 1);
        auto t1 = clk::now();
        auto t2 = clk::now();
        for (int i = 0; i < iters; ++i) scalar_analyze(fl.data(), fpitch, f0.data() + 8 * pitch, f1.data() + 8 * pitch, pitch, nBlkX, nBlkY, 0, 1);
        auto t3 = clk::now();
        printf("A analyze_frame: sad %.3f | scalar %.3f\n", ms(t0,t1)/iters, ms(t2,t3)/iters);
    }
    {
        int W = 360, H = 1080, pitch = W + 8;
        std::vector<uchar4x> s0((size_t)pitch * H), s1(s0.size()), s2(s0.size());
        for (size_t i = 0; i < s0.size(); ++i) { uint8_t a = rnd()&0xFF, b = rnd()&0xFF, c = rnd()&0xFF; s0[i] = {a,a,a,a}; s1[i] = {b,b,b,b}; s2[i] = {c,c,c,c}; }
        uint64_t r[4] = {0,0,0,0};
        int iters = 60;
        auto t0 = clk::now();
        for (int i = 0; i < iters; ++i) analyze_noise_sad(r, s0.data(), s1.data(), s2.data(), W, H, pitch);
        auto t1 = clk::now();
        auto t2 = clk::now();
        for (int i = 0; i < iters; ++i) cpu_analyze_noise_ref(r, s0.data(), s1.data(), s2.data(), W, H, pitch);
        auto t3 = clk::now();
        printf("B analyze_noise: sad %.3f | scalar %.3f\n", ms(t0,t1)/iters, ms(t2,t3)/iters);
    }
    {
        int W = 360, H = 1080, pitch = W + 8;
        std::vector<uchar4x> fa((size_t)pitch * (H + 8)), fb(fa.size());
        for (size_t i = 0; i < fa.size(); ++i) { uint8_t a = rnd()&0xFF, b = rnd()&0xFF; fa[i] = {a,a,a,a}; fb[i] = {b,b,b,b}; }
        uint64_t r[2] = {0,0};
        int iters = 60;
        auto t0 = clk::now();
        for (int i = 0; i < iters; ++i) analyze_diff_cur(r, fa.data() + 2*pitch, fb.data() + 2*pitch, W, H, pitch);
        auto t1 = clk::now();
        auto t2 = clk::now();
        for (int i = 0; i < iters; ++i) analyze_diff_hoist(r, fa.data() + 2*pitch, fb.data() + 2*pitch, W, H, pitch);
        auto t3 = clk::now();
        printf("C analyze_diff: cur %.3f | hoist %.3f\n", ms(t0,t1)/iters, ms(t2,t3)/iters);
    }
    {
        int W = 360, H = 1080, pitch = W + 8;
        std::vector<uchar4x> src((size_t)pitch * (H + 4)), d1(src.size()), d2(src.size());
        for (size_t i = 0; i < src.size(); ++i) { uint8_t a = rnd()&0xFF; src[i] = {a,a,a,a}; }
        int iters = 60;
        auto t0 = clk::now();
        for (int i = 0; i < iters; ++i) calc_combe_r023(d1.data() + 2*pitch, src.data() + 2*pitch, W, H, pitch);
        auto t1 = clk::now();
        auto t2 = clk::now();
        for (int i = 0; i < iters; ++i) calc_combe_r024(d2.data() + 2*pitch, src.data() + 2*pitch, W, H, pitch);
        auto t3 = clk::now();
        printf("D calc_combe: r023 %.3f | clampless %.3f\n", ms(t0,t1)/iters, ms(t2,t3)/iters);
    }
    {
        int wuv = 720, huv = 540, pitchY = wuv * 2 + 64, pitchUV = wuv + 16;
        std::vector<uint8_t> fY((size_t)pitchY * huv * 2), fu((size_t)pitchUV * huv), fv(fu.size());
        for (auto& v : fY) v = (uint8_t)(rnd() & 0xFF);
        int iters = 100;
        auto t0 = clk::now();
        for (int i = 0; i < iters; ++i) uvcoefs_cur(fY.data(), fu.data(), fv.data(), wuv, huv, pitchY, pitchUV);
        auto t1 = clk::now();
        auto t2 = clk::now();
        for (int i = 0; i < iters; ++i) uvcoefs_madd(fY.data(), fu.data(), fv.data(), wuv, huv, pitchY, pitchUV);
        auto t3 = clk::now();
        printf("E uvcoefs: cur %.3f | maddubs %.3f\n", ms(t0,t1)/iters, ms(t2,t3)/iters);
    }
    {
        __m256i s = _mm256_set1_epi16(12345);
        int iters = 100000000;
        __m128i acc = _mm_setzero_si128(), acc2 = _mm_setzero_si128();
        auto t0 = clk::now();
        for (int i = 0; i < iters; ++i) acc = _mm_add_epi8(acc, pack_cur(s));
        auto t1 = clk::now();
        for (int i = 0; i < iters; ++i) acc2 = _mm_add_epi8(acc2, pack_new(s));
        auto t2 = clk::now();
        printf("F pack: cur %.3f | permute4x64 %.3f  (chk %d)\n", ms(t0,t1), ms(t1,t2), _mm_cvtsi128_si32(_mm_xor_si128(acc, acc2)));
    }
    printf("BENCH DONE\n");
    return 0;
}

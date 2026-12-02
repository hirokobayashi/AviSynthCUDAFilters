// test_r020.cpp - TDD tests for analyze_frame 256-bit kernel (r020)
// r020: 256-bit loads + 256-bit u8 absdiff + TWO i16 accumulators (unrolled), 4 blocks/iter (bx += 8)
// Scalar reference: verbatim block-loop logic from CombingAnalyze.cu cpu path.
// Build: cl /O2 /EHsc /arch:AVX2 test_r020.cpp /Fe:test_r020.exe
// Run:   test_r020.exe          (functional)
//        test_r020.exe bench    (128bit-current vs 256bit-r020 throughput)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <windows.h>

typedef uint8_t pixel_t_;

static inline int ad_i(int a, int b) { return abs(a - b); }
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

enum { DC_OVERLAP = 4, DC_BLOCK_SIZE = 8 };

// scalar full-frame reference
static void scalar_analyze(uint8_t* flag, int fpitch,
    const uint8_t* f0, const uint8_t* f1, int pitch,
    int nBlkX, int nBlkY, int shift, int parity) {
    for (int by = 0; by < nBlkY - 1; ++by) {
        for (int bx = 0; bx < nBlkX - 1; ++bx) {
            int sum[4] = { 0 };
            for (int tx = 0; tx < DC_BLOCK_SIZE; ++tx) {
                int x = bx * DC_OVERLAP + tx;
                int y = by * DC_OVERLAP;
                {
                    int tmp = calc_combe_ref(f0[x + (y + 0) * pitch], f0[x + (y + 1) * pitch],
                                             f0[x + (y + 2) * pitch], f0[x + (y + 3) * pitch],
                                             f0[x + (y + 4) * pitch], f0[x + (y + 5) * pitch],
                                             f0[x + (y + 6) * pitch], f0[x + (y + 7) * pitch]);
                    if (parity) sum[0] += tmp; else sum[2] += tmp;
                }
                if (parity) {
                    sum[2] += calc_combe_ref(f1[x + (y + 0) * pitch], f0[x + (y + 1) * pitch],
                                             f1[x + (y + 2) * pitch], f0[x + (y + 3) * pitch],
                                             f1[x + (y + 4) * pitch], f0[x + (y + 5) * pitch],
                                             f1[x + (y + 6) * pitch], f0[x + (y + 7) * pitch]);
                } else {
                    sum[0] += calc_combe_ref(f0[x + (y + 0) * pitch], f1[x + (y + 1) * pitch],
                                             f0[x + (y + 2) * pitch], f1[x + (y + 3) * pitch],
                                             f0[x + (y + 4) * pitch], f1[x + (y + 5) * pitch],
                                             f0[x + (y + 6) * pitch], f1[x + (y + 7) * pitch]);
                }
                sum[1] += calc_diff_ref(f0[x + (y + 0) * pitch], f1[x + (y + 0) * pitch],
                                        f0[x + (y + 2) * pitch], f1[x + (y + 2) * pitch],
                                        f0[x + (y + 4) * pitch], f1[x + (y + 4) * pitch],
                                        f0[x + (y + 6) * pitch], f1[x + (y + 6) * pitch]);
                sum[3] += calc_diff_ref(f0[x + (y + 1) * pitch], f1[x + (y + 1) * pitch],
                                        f0[x + (y + 3) * pitch], f1[x + (y + 3) * pitch],
                                        f0[x + (y + 5) * pitch], f1[x + (y + 5) * pitch],
                                        f0[x + (y + 7) * pitch], f1[x + (y + 7) * pitch]);
            }
            flag[((bx + 1) + (2 * (by + 1) + 0) * fpitch) * 2 + 0] = (uint8_t)clamp255(sum[0] >> shift);
            flag[((bx + 1) + (2 * (by + 1) + 0) * fpitch) * 2 + 1] = (uint8_t)clamp255(sum[1] >> shift);
            flag[((bx + 1) + (2 * (by + 1) + 1) * fpitch) * 2 + 0] = (uint8_t)clamp255(sum[2] >> shift);
            flag[((bx + 1) + (2 * (by + 1) + 1) * fpitch) * 2 + 1] = (uint8_t)clamp255(sum[3] >> shift);
        }
    }
}

// ===== AVX2 helpers =====
static __forceinline __m128i ad8(__m128i a, __m128i b) {
    return _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a));
}
static __forceinline __m256i ad8_2(__m256i a, __m256i b) {
    return _mm256_or_si256(_mm256_subs_epu8(a, b), _mm256_subs_epu8(b, a));
}
static __forceinline __m256i w8(__m128i a) { return _mm256_cvtepu8_epi16(a); }
static __forceinline __m256i w8a(__m256i acc, __m128i a) { return _mm256_add_epi16(acc, w8(a)); }
static __forceinline __m256i w8s(__m256i acc, __m128i a) { return _mm256_sub_epi16(acc, w8(a)); }
static __forceinline __m256i w8a2(__m256i acc, __m256i a) { return _mm256_add_epi16(acc, a); }
static __forceinline __m256i w8s2(__m256i acc, __m256i a) { return _mm256_sub_epi16(acc, a); }
// split 256-bit u8 term into two 256-bit i16 (low half / high half widened)
static __forceinline void splitw(__m256i t, __m256i* lo, __m256i* hi) {
    *lo = w8(_mm256_castsi256_si128(t));
    *hi = w8(_mm256_extracti128_si256(t, 1));
}

// 16-px combe into ONE 256-bit i16 accumulator (r-current form, for the 128-bit kernel & tail)
static __forceinline __m256i combe16(__m128i L0, __m128i L1, __m128i L2, __m128i L3,
                                      __m128i L4, __m128i L5, __m128i L6, __m128i L7) {
    __m256i acc = w8(ad8(L1, L2));
    acc = w8a(acc, ad8(L2, L3));
    acc = w8a(acc, ad8(L3, L4));
    acc = w8a(acc, ad8(L4, L5));
    acc = w8a(acc, ad8(L5, L6));
    acc = w8a(acc, ad8(L0, L7));
    acc = w8s(acc, ad8(L0, L2));
    acc = w8s(acc, ad8(L2, L4));
    acc = w8s(acc, ad8(L4, L6));
    acc = w8s(acc, ad8(L1, L3));
    acc = w8s(acc, ad8(L3, L5));
    acc = w8s(acc, ad8(L5, L7));
    return acc;
}
static __forceinline __m256i diff16(__m128i p0, __m128i q0, __m128i p1, __m128i q1,
                                     __m128i p2, __m128i q2, __m128i p3, __m128i q3) {
    __m256i acc = w8(ad8(p0, q0));
    acc = w8a(acc, ad8(p1, q1));
    acc = w8a(acc, ad8(p2, q2));
    acc = w8a(acc, ad8(p3, q3));
    return acc;
}

// 32-px combe into TWO 256-bit i16 accumulators (r020)
static __forceinline void combe32(__m256i L0, __m256i L1, __m256i L2, __m256i L3,
                                   __m256i L4, __m256i L5, __m256i L6, __m256i L7,
                                   __m256i* oLo, __m256i* oHi) {
    __m256i A1 = ad8_2(L1, L2), A2 = ad8_2(L2, L3), A3 = ad8_2(L3, L4),
            A4 = ad8_2(L4, L5), A5 = ad8_2(L5, L6), D8 = ad8_2(L0, L7);
    __m256i E0 = ad8_2(L0, L2), E1 = ad8_2(L2, L4), E2 = ad8_2(L4, L6);
    __m256i O1 = ad8_2(L1, L3), O2 = ad8_2(L3, L5), O3 = ad8_2(L5, L7);
    __m256i lo, hi;
    splitw(A1, &lo, &hi);
    { __m256i a, b; splitw(A2, &a, &b); lo = w8a2(lo, a); hi = w8a2(hi, b); }
    { __m256i a, b; splitw(A3, &a, &b); lo = w8a2(lo, a); hi = w8a2(hi, b); }
    { __m256i a, b; splitw(A4, &a, &b); lo = w8a2(lo, a); hi = w8a2(hi, b); }
    { __m256i a, b; splitw(A5, &a, &b); lo = w8a2(lo, a); hi = w8a2(hi, b); }
    { __m256i a, b; splitw(D8, &a, &b); lo = w8a2(lo, a); hi = w8a2(hi, b); }
    { __m256i a, b; splitw(E0, &a, &b); lo = w8s2(lo, a); hi = w8s2(hi, b); }
    { __m256i a, b; splitw(E1, &a, &b); lo = w8s2(lo, a); hi = w8s2(hi, b); }
    { __m256i a, b; splitw(E2, &a, &b); lo = w8s2(lo, a); hi = w8s2(hi, b); }
    { __m256i a, b; splitw(O1, &a, &b); lo = w8s2(lo, a); hi = w8s2(hi, b); }
    { __m256i a, b; splitw(O2, &a, &b); lo = w8s2(lo, a); hi = w8s2(hi, b); }
    { __m256i a, b; splitw(O3, &a, &b); lo = w8s2(lo, a); hi = w8s2(hi, b); }
    *oLo = lo; *oHi = hi;
}
static __forceinline void diff32(__m256i p0, __m256i q0, __m256i p1, __m256i q1,
                                  __m256i p2, __m256i q2, __m256i p3, __m256i q3,
                                  __m256i* oLo, __m256i* oHi) {
    __m256i D0 = ad8_2(p0, q0), D1 = ad8_2(p1, q1), D2 = ad8_2(p2, q2), D3 = ad8_2(p3, q3);
    __m256i lo, hi;
    splitw(D0, &lo, &hi);
    { __m256i a, b; splitw(D1, &a, &b); lo = w8a2(lo, a); hi = w8a2(hi, b); }
    { __m256i a, b; splitw(D2, &a, &b); lo = w8a2(lo, a); hi = w8a2(hi, b); }
    { __m256i a, b; splitw(D3, &a, &b); lo = w8a2(lo, a); hi = w8a2(hi, b); }
    *oLo = lo; *oHi = hi;
}

static __forceinline int hsum4(__m128i x) {
    __m128i sh = _mm_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2));
    __m128i p = _mm_add_epi32(x, sh);
    __m128i q = _mm_shuffle_epi32(p, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(p, q));
}
static __forceinline void reduce2(__m256i v, int* oA, int* oB) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i P = _mm256_madd_epi16(v, ones);
    *oA = hsum4(_mm256_castsi256_si128(P));
    *oB = hsum4(_mm256_extracti128_si256(P, 1));
}
static __forceinline void store_block(uint8_t* flag, int fpitch, int bx, int by,
                                       int shift, int s0, int s1, int s2, int s3) {
    uint8_t* r0 = flag + ((bx + 1) + (2 * (by + 1) + 0) * fpitch) * 2;
    uint8_t* r1 = flag + ((bx + 1) + (2 * (by + 1) + 1) * fpitch) * 2;
    r0[0] = (uint8_t)clamp255(s0 >> shift); r0[1] = (uint8_t)clamp255(s1 >> shift);
    r1[0] = (uint8_t)clamp255(s2 >> shift); r1[1] = (uint8_t)clamp255(s3 >> shift);
}

// scalar tail for one block
static void block_scalar(uint8_t* flag, int fpitch, const uint8_t* f0, const uint8_t* f1,
                          int pitch, int bx, int by, int shift, int parity) {
    int sum[4] = { 0 };
    for (int tx = 0; tx < DC_BLOCK_SIZE; ++tx) {
        int x = bx * DC_OVERLAP + tx;
        int y = by * DC_OVERLAP;
        int tmp = calc_combe_ref(f0[x + (y + 0) * pitch], f0[x + (y + 1) * pitch],
                                 f0[x + (y + 2) * pitch], f0[x + (y + 3) * pitch],
                                 f0[x + (y + 4) * pitch], f0[x + (y + 5) * pitch],
                                 f0[x + (y + 6) * pitch], f0[x + (y + 7) * pitch]);
        if (parity) sum[0] += tmp; else sum[2] += tmp;
        if (parity)
            sum[2] += calc_combe_ref(f1[x + (y + 0) * pitch], f0[x + (y + 1) * pitch],
                                     f1[x + (y + 2) * pitch], f0[x + (y + 3) * pitch],
                                     f1[x + (y + 4) * pitch], f0[x + (y + 5) * pitch],
                                     f1[x + (y + 6) * pitch], f0[x + (y + 7) * pitch]);
        else
            sum[0] += calc_combe_ref(f0[x + (y + 0) * pitch], f1[x + (y + 1) * pitch],
                                     f0[x + (y + 2) * pitch], f1[x + (y + 3) * pitch],
                                     f0[x + (y + 4) * pitch], f1[x + (y + 5) * pitch],
                                     f0[x + (y + 6) * pitch], f1[x + (y + 7) * pitch]);
        sum[1] += calc_diff_ref(f0[x + (y + 0) * pitch], f1[x + (y + 0) * pitch],
                                f0[x + (y + 2) * pitch], f1[x + (y + 2) * pitch],
                                f0[x + (y + 4) * pitch], f1[x + (y + 4) * pitch],
                                f0[x + (y + 6) * pitch], f1[x + (y + 6) * pitch]);
        sum[3] += calc_diff_ref(f0[x + (y + 1) * pitch], f1[x + (y + 1) * pitch],
                                f0[x + (y + 3) * pitch], f1[x + (y + 3) * pitch],
                                f0[x + (y + 5) * pitch], f1[x + (y + 5) * pitch],
                                f0[x + (y + 7) * pitch], f1[x + (y + 7) * pitch]);
    }
    store_block(flag, fpitch, bx, by, shift, sum[0], sum[1], sum[2], sum[3]);
}

// ============================================================
// KERNEL (current, 128-bit absdiff): for bench comparison
// ============================================================
static void analyze_128(uint8_t* flag, int fpitch,
    const uint8_t* f0, const uint8_t* f1, int pitch,
    int nBlkX, int nBlkY, int shift, int parity) {
    for (int by = 0; by < nBlkY - 1; ++by) {
        int y = by * DC_OVERLAP;
        for (int pass = 0; pass < 2; ++pass) {
            int bx = pass;
            for (; bx + 2 <= nBlkX - 2; bx += 4) {
                int x0 = bx * DC_OVERLAP;
                __m128i F0[8], F1[8];
                for (int k = 0; k < 8; ++k) {
                    F0[k] = _mm_loadu_si128((const __m128i*)(f0 + (size_t)(y + k) * pitch + x0));
                    F1[k] = _mm_loadu_si128((const __m128i*)(f1 + (size_t)(y + k) * pitch + x0));
                }
                __m256i cA = combe16(F0[0], F0[1], F0[2], F0[3], F0[4], F0[5], F0[6], F0[7]);
                __m128i I0 = parity ? F1[0] : F0[0];
                __m128i I1 = parity ? F0[1] : F1[1];
                __m128i I2 = parity ? F1[2] : F0[2];
                __m128i I3 = parity ? F0[3] : F1[3];
                __m128i I4 = parity ? F1[4] : F0[4];
                __m128i I5 = parity ? F0[5] : F1[5];
                __m128i I6 = parity ? F1[6] : F0[6];
                __m128i I7 = parity ? F0[7] : F1[7];
                __m256i cB = combe16(I0, I1, I2, I3, I4, I5, I6, I7);
                __m256i dT = diff16(F0[0], F1[0], F0[2], F1[2], F0[4], F1[4], F0[6], F1[6]);
                __m256i dB = diff16(F0[1], F1[1], F0[3], F1[3], F0[5], F1[5], F0[7], F1[7]);
                int A0, B0, A2, B2, A1, B1, A3, B3;
                reduce2(cA, &A0, &B0);
                reduce2(cB, &A2, &B2);
                reduce2(dT, &A1, &B1);
                reduce2(dB, &A3, &B3);
                int sA0 = parity ? A0 : A2;
                int sB0 = parity ? B0 : B2;
                int sA2 = parity ? A2 : A0;
                int sB2 = parity ? B2 : B0;
                store_block(flag, fpitch, bx,     by, shift, sA0, A1, sA2, A3);
                store_block(flag, fpitch, bx + 2, by, shift, sB0, B1, sB2, B3);
            }
            for (; bx <= nBlkX - 2; bx += 2)
                block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, parity);
        }
    }
}

// ============================================================
// KERNEL r020 (256-bit absdiff, 2 unrolled accumulators, bx += 8)
// ============================================================
static void analyze_256(uint8_t* flag, int fpitch,
    const uint8_t* f0, const uint8_t* f1, int pitch,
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
                // combe A (f0 top/bottom): 32 px -> 2 accumulators
                __m256i cA0, cA1;
                combe32(F0[0], F0[1], F0[2], F0[3], F0[4], F0[5], F0[6], F0[7], &cA0, &cA1);
                // combe B: row-wise interleave (same rule per 128-bit half)
                __m256i I0[8];
                for (int k = 0; k < 8; ++k)
                    I0[k] = (k % 2 == 0) ? (parity ? F1[k] : F0[k]) : (parity ? F0[k] : F1[k]);
                __m256i cB0, cB1;
                combe32(I0[0], I0[1], I0[2], I0[3], I0[4], I0[5], I0[6], I0[7], &cB0, &cB1);
                // diff T/B
                __m256i dT0, dT1, dB0, dB1;
                diff32(F0[0], F1[0], F0[2], F1[2], F0[4], F1[4], F0[6], F1[6], &dT0, &dT1);
                diff32(F0[1], F1[1], F0[3], F1[3], F0[5], F1[5], F0[7], F1[7], &dB0, &dB1);
                int cA_bx, cA_bx2, cA_bx4, cA_bx6, cB_bx, cB_bx2, cB_bx4, cB_bx6;
                reduce2(cA0, &cA_bx, &cA_bx2);
                reduce2(cA1, &cA_bx4, &cA_bx6);
                reduce2(cB0, &cB_bx, &cB_bx2);
                reduce2(cB1, &cB_bx4, &cB_bx6);
                int T0, T1, U0, U1, T2, T3, U2, U3;
                reduce2(dT0, &T0, &U0);
                reduce2(dT1, &T1, &U1);
                reduce2(dB0, &T2, &U2);
                reduce2(dB1, &T3, &U3);
                // blocks: bx, bx+2 from cA0/cB0 lo/hi; bx+4, bx+6 from cA1/cB1 lo/hi
                // sum0 (top combe): parity? cA : cB ; sum2 (bottom combe): parity? cB : cA
                int s0_0 = parity ? cA_bx  : cB_bx,   s2_0 = parity ? cB_bx  : cA_bx;
                int s0_1 = parity ? cA_bx2 : cB_bx2,  s2_1 = parity ? cB_bx2 : cA_bx2;
                int s0_2 = parity ? cA_bx4 : cB_bx4,  s2_2 = parity ? cB_bx4 : cA_bx4;
                int s0_3 = parity ? cA_bx6 : cB_bx6,  s2_3 = parity ? cB_bx6 : cA_bx6;
                store_block(flag, fpitch, bx,     by, shift, s0_0, T0, s2_0, T2);
                store_block(flag, fpitch, bx + 2, by, shift, s0_1, U0, s2_1, U2);
                store_block(flag, fpitch, bx + 4, by, shift, s0_2, T1, s2_2, T3);
                store_block(flag, fpitch, bx + 6, by, shift, s0_3, U1, s2_3, U3);
            }
            for (; bx <= nBlkX - 2; bx += 2)
                block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, parity);
        }
    }
}

// ============================================================
// TESTS
// ============================================================
static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static inline uint64_t rnd() {
    g_state ^= g_state << 13; g_state ^= g_state >> 7; g_state ^= g_state << 17;
    return g_state;
}
static int g_fail = 0, g_total = 0;
static void report(const char* name, long long cases, int bad) {
    ++g_total;
    printf("  %-30s cases=%lld bad=%d %s\n", name, cases, bad, bad ? "FAIL" : "PASS");
    if (bad) ++g_fail;
}

static void test_analyze_256() {
    int bad = 0; long long cases = 0;
    int nBlkXs[] = { 8, 9, 10, 15, 16, 17, 23, 31 };  // covers 0..3 256-bit iters + tails
    int pitch = 512, height = 40, nBlkY = 8;
    size_t srcsz = (size_t)pitch * (height + 16) + 64;
    size_t flagsz = (size_t)64 * 32;
    uint8_t* f0 = (uint8_t*)_aligned_malloc(srcsz, 32);
    uint8_t* f1 = (uint8_t*)_aligned_malloc(srcsz, 32);
    uint8_t* ref = (uint8_t*)malloc(flagsz);
    uint8_t* out = (uint8_t*)malloc(flagsz);
    for (int xi = 0; xi < 8; ++xi) {
        int nBlkX = nBlkXs[xi];
        for (int pat = 0; pat < 5; ++pat) {
            for (size_t i = 0; i < srcsz; ++i) {
                uint8_t v;
                if (pat == 0) v = (uint8_t)rnd();
                else if (pat == 1) v = 0;
                else if (pat == 2) v = 255;
                else if (pat == 3) v = (i & 1) ? 255 : 0;
                else v = (uint8_t)(i * 7);
                f0[i] = v; f1[i] = (uint8_t)rnd();
            }
            for (int parity = 0; parity < 2; ++parity) {
                for (int shift = 0; shift <= 4; ++shift) {
                    memset(ref, 0xAB, flagsz); memset(out, 0xAB, flagsz);
                    scalar_analyze(ref, 64, f0, f1, pitch, nBlkX, nBlkY, shift, parity);
                    analyze_256(out, 64, f0, f1, pitch, nBlkX, nBlkY, shift, parity);
                    ++cases;
                    if (memcmp(ref, out, flagsz) != 0) {
                        ++bad;
                        if (bad <= 3) {
                            printf("    mismatch nBlkX=%d pat=%d parity=%d shift=%d at:", nBlkX, pat, parity, shift);
                            int shown = 0;
                            for (size_t i = 0; i < flagsz && shown < 4; ++i)
                                if (ref[i] != out[i]) { printf(" [%zu]%02x!=%02x", i, ref[i], out[i]); ++shown; }
                            printf("\n");
                        }
                    }
                }
            }
        }
    }
    _aligned_free(f0); _aligned_free(f1); free(ref); free(out);
    report("analyze_256 (frame)", cases, bad);
}

// ---- bench: 128-bit current vs 256-bit r020 ----
static double now_ms() {
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return 1000.0 * t.QuadPart / f.QuadPart;
}
static void bench() {
    const int nBlkX = 120, nBlkY = 68, pitch = 512;  // ~480x270 region
    const int width = nBlkX * DC_OVERLAP + 8, height = nBlkY * DC_OVERLAP + 8;
    size_t srcsz = (size_t)pitch * (height + 16) + 64;
    size_t flagsz = (size_t)(nBlkX + 2) * 2 * (nBlkY + 2) * 2 + 64;
    uint8_t* f0 = (uint8_t*)_aligned_malloc(srcsz, 32);
    uint8_t* f1 = (uint8_t*)_aligned_malloc(srcsz, 32);
    uint8_t* fl = (uint8_t*)malloc(flagsz);
    for (size_t i = 0; i < srcsz; ++i) { f0[i] = (uint8_t)rnd(); f1[i] = (uint8_t)rnd(); }
    const int iters = 300;
    double t0, t1, t2;
    t0 = now_ms();
    for (int i = 0; i < iters; ++i) analyze_128(fl, nBlkX + 2, f0, f1, pitch, nBlkX, nBlkY, 4, 1);
    t1 = now_ms();
    for (int i = 0; i < iters; ++i) analyze_256(fl, nBlkX + 2, f0, f1, pitch, nBlkX, nBlkY, 4, 1);
    t2 = now_ms();
    printf("analyze_frame: 128bit(cur) %.1f ms  256bit(r020) %.1f ms  (%.2fx)\n", t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1));
    _aligned_free(f0); _aligned_free(f1); free(fl);
}

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "bench")) { bench(); return 0; }
    printf("r020 functional tests (analyze_frame 256-bit)\n");
    test_analyze_256();
    printf("\n%s (%d test groups, %d failed)\n", g_fail ? "TESTS_FAILED" : "ALL_TESTS_PASSED", g_total, g_fail);
    return g_fail ? 1 : 0;
}

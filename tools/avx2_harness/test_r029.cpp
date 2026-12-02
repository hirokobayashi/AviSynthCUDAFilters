// test_r029.cpp - TDD tests for r029: analyze_frame single-pass unified (Part A/C),
// merge_static i16 direct form with c<=128 clamp (Part B)
// Scalar references: verbatim from CombingAnalyze.cu / DecombeUCF.cu / KFMFilterBase.cu.
// Build (WSL): g++ -O2 -mavx2 -mpopcnt -o test_r029 test_r029.cpp
// Run:         ./test_r029          (functional + timing, no bench arg)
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
template<bool PARITY>
static void analyze_sad_par(uint8_t* flag, int fpitch, const uint8_t* f0, const uint8_t* f1, int pitch,
    int nBlkX, int nBlkY, int shift) {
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
                    I0[k] = (k % 2 == 0) ? (PARITY ? F1[k] : F0[k]) : (PARITY ? F0[k] : F1[k]);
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
                int s0_0 = PARITY ? A_bx  : B_bx,   s2_0 = PARITY ? B_bx  : A_bx;
                int s0_1 = PARITY ? A_bx2 : B_bx2,  s2_1 = PARITY ? B_bx2 : A_bx2;
                int s0_2 = PARITY ? A_bx4 : B_bx4,  s2_2 = PARITY ? B_bx4 : A_bx4;
                int s0_3 = PARITY ? A_bx6 : B_bx6,  s2_3 = PARITY ? B_bx6 : A_bx6;
                store_block(flag, fpitch, bx,     by, shift, s0_0, T0, s2_0, U0);
                store_block(flag, fpitch, bx + 2, by, shift, s0_1, T1, s2_1, U1);
                store_block(flag, fpitch, bx + 4, by, shift, s0_2, T2, s2_2, U2);
                store_block(flag, fpitch, bx + 6, by, shift, s0_3, T3, s2_3, U3);
            }
            for (; bx <= nBlkX - 2; bx += 2)
                block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, PARITY);
        }
    }
}
// Part B cur: merge_static i32 (r021 form, verbatim from MergeStatic.cu)
static __m256i msw_widen8(const uint8_t* p) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
}
static void msw_store8(uint8_t* p, __m256i v) {
    const __m256i sel = _mm256_setr_epi8(0,4,8,12, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1,
                                      0,4,8,12, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1);
    __m256i b = _mm256_shuffle_epi8(v, sel);
    *(int32_t*)(p)     = _mm_cvtsi128_si32(_mm256_castsi256_si128(b));
    *(int32_t*)(p + 4) = _mm_cvtsi128_si32(_mm256_extracti128_si256(b, 1));
}
static void merge_static_cur(uint8_t* dst, const uint8_t* s60, const uint8_t* s30, const uint8_t* fl,
    int width, int height, int pitch) {
    const __m256i v64 = _mm256_set1_epi32(64);
    for (int y = 0; y < height; ++y) {
        const uint8_t* r60 = s60 + (size_t)y * pitch;
        const uint8_t* r30 = s30 + (size_t)y * pitch;
        const uint8_t* rfl = fl + (size_t)y * pitch;
        uint8_t* rd = dst + (size_t)y * pitch;
        int nb = width;
        int b = 0;
        for (; b + 32 <= nb; b += 32) {
            for (int k = 0; k < 4; ++k) {
                __m256i c = msw_widen8(rfl + b + 8 * k);
                __m256i a = msw_widen8(r30 + b + 8 * k);
                __m256i w = msw_widen8(r60 + b + 8 * k);
                __m256i t = _mm256_mullo_epi32(c, _mm256_sub_epi32(a, w));
                t = _mm256_add_epi32(t, _mm256_slli_epi32(w, 7));
                t = _mm256_add_epi32(t, v64);
                t = _mm256_srai_epi32(t, 7);
                msw_store8(rd + b + 8 * k, t);
            }
        }
        for (; b < nb; ++b) {
            int c = rfl[b], v30 = r30[b], v60 = r60[b];
            rd[b] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
        }
    }
}
// Part B new (#7): merge_static i16 direct form
// t = c*v30 + (128-c)*v60 + 64 in [64, 32704] for c <= 128 (weights sum to 128).
// In-pipeline producers (and_coefs: max(combe+diff,0)*128+0.5 cast) output c <= 128.
// c > 128 would wrap i16, so c is clamped (min_epu16) - out-of-range input
// saturates to c=128 behavior (documented, defined behavior, differs from
// scalar reference only for out-of-spec c).
static void merge_static_i16(uint8_t* dst, const uint8_t* s60, const uint8_t* s30, const uint8_t* fl,
    int width, int height, int pitch) {
    const __m256i v128 = _mm256_set1_epi16(128), v64 = _mm256_set1_epi16(64);
    for (int y = 0; y < height; ++y) {
        const uint8_t* r60 = s60 + (size_t)y * pitch;
        const uint8_t* r30 = s30 + (size_t)y * pitch;
        const uint8_t* rfl = fl + (size_t)y * pitch;
        uint8_t* rd = dst + (size_t)y * pitch;
        int nb = width;
        int b = 0;
        for (; b + 32 <= nb; b += 32) {
            __m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b)));
            __m256i c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b + 16)));
            __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b)));
            __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b + 16)));
            __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b)));
            __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b + 16)));
            c0 = _mm256_min_epu16(c0, v128);   // c<=128 guard (see header comment)
            c1 = _mm256_min_epu16(c1, v128);
            __m256i t0 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c0, a0),
                            _mm256_mullo_epi16(_mm256_sub_epi16(v128, c0), w0)));
            __m256i t1 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c1, a1),
                            _mm256_mullo_epi16(_mm256_sub_epi16(v128, c1), w1)));
            t0 = _mm256_srli_epi16(t0, 7);
            t1 = _mm256_srli_epi16(t1, 7);
            _mm256_storeu_si256((__m256i*)(rd + b), _mm256_permute4x64_epi64(_mm256_packus_epi16(t0, t1), 0xD8));
        }
        for (; b < nb; ++b) {
            int c = rfl[b] > 128 ? 128 : rfl[b], v30 = r30[b], v60 = r60[b];
            rd[b] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
        }
    }
}
// scalar reference (cpu_merge_static verbatim, int math, exact for all c)
static void merge_static_ref(uint8_t* dst, const uint8_t* s60, const uint8_t* s30, const uint8_t* fl,
    int width, int height, int pitch) {
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        int c = fl[x + (size_t)y * pitch], v30 = s30[x + (size_t)y * pitch], v60 = s60[x + (size_t)y * pitch];
        dst[x + (size_t)y * pitch] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
    }
}
// Part C (#4+#5): single-pass analyze with parity template + chunk rotation.
// Even blocks {bx, bx+2, bx+4, bx+6} come from chunk A = [x0, x0+32).
// Odd blocks {bx+1, bx+3, bx+5, bx+7} come from the 4-byte-shifted window
// [x0+4, x0+36), built with 2 ops per row: L = permute2x128(A, B, 0x21)
// (L.lo = A.hi, L.hi = B.lo) then alignr(L, A, 4) = A.lo[4:16]++A.hi[0:4]
// in lane0 and A.hi[4:16]++B.lo[0:4] in lane1 = contiguous [x0+4, x0+36).
// B = next chunk [x0+32, x0+64) is carried to the next iteration as the new A,
// halving the band's load traffic (16 loads / 16 blocks vs 32).
template<bool PARITY>
static void analyze_sad_uni(uint8_t* flag, int fpitch, const uint8_t* f0, const uint8_t* f1, int pitch,
    int nBlkX, int nBlkY, int shift) {
    for (int by = 0; by < nBlkY - 1; ++by) {
        int y = by * DC_OVERLAP;
        int bx = 0;
        if (bx + 7 <= nBlkX - 2) {
            __m256i A0[8], A1[8];
            for (int k = 0; k < 8; ++k) {
                A0[k] = _mm256_loadu_si256((const __m256i*)(f0 + (size_t)(y + k) * pitch));
                A1[k] = _mm256_loadu_si256((const __m256i*)(f1 + (size_t)(y + k) * pitch));
            }
            while (true) {
                int x0 = bx * DC_OVERLAP;
                __m256i B0[8], B1[8];
                for (int k = 0; k < 8; ++k) {
                    B0[k] = _mm256_loadu_si256((const __m256i*)(f0 + (size_t)(y + k) * pitch + x0 + 32));
                    B1[k] = _mm256_loadu_si256((const __m256i*)(f1 + (size_t)(y + k) * pitch + x0 + 32));
                }
                // even group from A
                __m256i cA = combe32_sad(A0[0], A0[1], A0[2], A0[3], A0[4], A0[5], A0[6], A0[7]);
                __m256i I0[8];
                for (int k = 0; k < 8; ++k)
                    I0[k] = (k % 2 == 0) ? (PARITY ? A1[k] : A0[k]) : (PARITY ? A0[k] : A1[k]);
                __m256i cB = combe32_sad(I0[0], I0[1], I0[2], I0[3], I0[4], I0[5], I0[6], I0[7]);
                __m256i dT = diff32_sad(A0[0], A1[0], A0[2], A1[2], A0[4], A1[4], A0[6], A1[6]);
                __m256i dB = diff32_sad(A0[1], A1[1], A0[3], A1[3], A0[5], A1[5], A0[7], A1[7]);
                int Ae0 = lane_epi64_as_int(cA, 0), Ae1 = lane_epi64_as_int(cA, 1), Ae2 = lane_epi64_as_int(cA, 2), Ae3 = lane_epi64_as_int(cA, 3);
                int Be0 = lane_epi64_as_int(cB, 0), Be1 = lane_epi64_as_int(cB, 1), Be2 = lane_epi64_as_int(cB, 2), Be3 = lane_epi64_as_int(cB, 3);
                int Te0 = lane_epi64_as_int(dT, 0), Te1 = lane_epi64_as_int(dT, 1), Te2 = lane_epi64_as_int(dT, 2), Te3 = lane_epi64_as_int(dT, 3);
                int Ue0 = lane_epi64_as_int(dB, 0), Ue1 = lane_epi64_as_int(dB, 1), Ue2 = lane_epi64_as_int(dB, 2), Ue3 = lane_epi64_as_int(dB, 3);
                // odd group from S = alignr(permute2x128(A,B,0x21), A, 4) = [x0+4, x0+36)
                __m256i S0[8], S1[8];
                for (int k = 0; k < 8; ++k) {
                    __m256i L0 = _mm256_permute2x128_si256(A0[k], B0[k], 0x21);
                    __m256i L1 = _mm256_permute2x128_si256(A1[k], B1[k], 0x21);
                    S0[k] = _mm256_alignr_epi8(L0, A0[k], 4);
                    S1[k] = _mm256_alignr_epi8(L1, A1[k], 4);
                }
                __m256i cAs = combe32_sad(S0[0], S0[1], S0[2], S0[3], S0[4], S0[5], S0[6], S0[7]);
                __m256i I1[8];
                for (int k = 0; k < 8; ++k)
                    I1[k] = (k % 2 == 0) ? (PARITY ? S1[k] : S0[k]) : (PARITY ? S0[k] : S1[k]);
                __m256i cBs = combe32_sad(I1[0], I1[1], I1[2], I1[3], I1[4], I1[5], I1[6], I1[7]);
                __m256i dTs = diff32_sad(S0[0], S1[0], S0[2], S1[2], S0[4], S1[4], S0[6], S1[6]);
                __m256i dBs = diff32_sad(S0[1], S1[1], S0[3], S1[3], S0[5], S1[5], S0[7], S1[7]);
                int Ao0 = lane_epi64_as_int(cAs, 0), Ao1 = lane_epi64_as_int(cAs, 1), Ao2 = lane_epi64_as_int(cAs, 2), Ao3 = lane_epi64_as_int(cAs, 3);
                int Bo0 = lane_epi64_as_int(cBs, 0), Bo1 = lane_epi64_as_int(cBs, 1), Bo2 = lane_epi64_as_int(cBs, 2), Bo3 = lane_epi64_as_int(cBs, 3);
                int To0 = lane_epi64_as_int(dTs, 0), To1 = lane_epi64_as_int(dTs, 1), To2 = lane_epi64_as_int(dTs, 2), To3 = lane_epi64_as_int(dTs, 3);
                int Uo0 = lane_epi64_as_int(dBs, 0), Uo1 = lane_epi64_as_int(dBs, 1), Uo2 = lane_epi64_as_int(dBs, 2), Uo3 = lane_epi64_as_int(dBs, 3);
                // store even blocks (parity swap)
                int s0e0 = PARITY ? Ae0 : Be0, s2e0 = PARITY ? Be0 : Ae0;
                int s0e1 = PARITY ? Ae1 : Be1, s2e1 = PARITY ? Be1 : Ae1;
                int s0e2 = PARITY ? Ae2 : Be2, s2e2 = PARITY ? Be2 : Ae2;
                int s0e3 = PARITY ? Ae3 : Be3, s2e3 = PARITY ? Be3 : Ae3;
                store_block(flag, fpitch, bx,     by, shift, s0e0, Te0, s2e0, Ue0);
                store_block(flag, fpitch, bx + 2, by, shift, s0e1, Te1, s2e1, Ue1);
                store_block(flag, fpitch, bx + 4, by, shift, s0e2, Te2, s2e2, Ue2);
                store_block(flag, fpitch, bx + 6, by, shift, s0e3, Te3, s2e3, Ue3);
                // store odd blocks
                int s0o0 = PARITY ? Ao0 : Bo0, s2o0 = PARITY ? Bo0 : Ao0;
                int s0o1 = PARITY ? Ao1 : Bo1, s2o1 = PARITY ? Bo1 : Ao1;
                int s0o2 = PARITY ? Ao2 : Bo2, s2o2 = PARITY ? Bo2 : Ao2;
                int s0o3 = PARITY ? Ao3 : Bo3, s2o3 = PARITY ? Bo3 : Ao3;
                store_block(flag, fpitch, bx + 1, by, shift, s0o0, To0, s2o0, Uo0);
                store_block(flag, fpitch, bx + 3, by, shift, s0o1, To1, s2o1, Uo1);
                store_block(flag, fpitch, bx + 5, by, shift, s0o2, To2, s2o2, Uo2);
                store_block(flag, fpitch, bx + 7, by, shift, s0o3, To3, s2o3, Uo3);
                bx += 8;
                if (bx + 7 > nBlkX - 2) break;
                for (int k = 0; k < 8; ++k) { A0[k] = B0[k]; A1[k] = B1[k]; }
            }
        }
        for (; bx <= nBlkX - 2; ++bx)
            block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, PARITY);
    }
}

// wrappers so templated kernels fit the runtime-parity fn-pointer bench signature
static void par_wrap_t(uint8_t* f, int fp, const uint8_t* a, const uint8_t* b, int p, int nx, int ny, int s, bool) { analyze_sad_par<true>(f, fp, a, b, p, nx, ny, s); }
static void uni_wrap_t(uint8_t* f, int fp, const uint8_t* a, const uint8_t* b, int p, int nx, int ny, int s, bool) { analyze_sad_uni<true>(f, fp, a, b, p, nx, ny, s); }

// ===== bench frameworks =====
static void bench_now(const char* name, void(*fn)(uint8_t*, int, const uint8_t*, const uint8_t*, int, int, int, int, bool), double* out) {
    int nBlkX = 180, nBlkY = 68, shift = 0;
    int W = nBlkX * 4 + 80, H = nBlkY * 4 + 16, pitch = W + 13;
    std::vector<uint8_t> f0((size_t)pitch * H), f1((size_t)pitch * H);
    for (size_t i = 0; i < f0.size(); ++i) { f0[i] = rnd() & 0xFF; f1[i] = rnd() & 0xFF; }
    int fpitch = nBlkX * 2 + 4;
    std::vector<uint8_t> g((size_t)fpitch * (nBlkY * 2 + 4));
    const uint8_t* s0 = f0.data() + 8 * pitch + 8, * s1 = f1.data() + 8 * pitch + 8;
    fn(g.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift, true);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 12; ++r) fn(g.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift, true);
    auto t1 = std::chrono::steady_clock::now();
    *out = std::chrono::duration<double, std::milli>(t1 - t0).count() / 12.0;
    printf("%s: %.3f ms\\n", name, *out);
}
static void bench_merge(const char* name, void(*fn)(uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, int, int, int), double* out) {
    int width = 1440, height = 1080, pitch = width + 16;
    std::vector<uint8_t> s60((size_t)pitch * height), s30((size_t)pitch * height), fl((size_t)pitch * height), d1((size_t)pitch * height);
    for (size_t i = 0; i < s60.size(); ++i) { s60[i] = rnd() & 0xFF; s30[i] = rnd() & 0xFF; fl[i] = rnd() % 129; }
    fn(d1.data(), s60.data(), s30.data(), fl.data(), width, height, pitch);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 10; ++r) fn(d1.data(), s60.data(), s30.data(), fl.data(), width, height, pitch);
    auto t1 = std::chrono::steady_clock::now();
    *out = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;
    printf("%s: %.3f ms\\n", name, *out);
}

int main() {
    int fail = 0;
    // ---- Part A (#5): parity-templated analyze vs scalar ----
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
            if (par) { scalar_analyze(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, true); analyze_sad_par<true>(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift); }
            else     { scalar_analyze(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, false); analyze_sad_par<false>(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift); }
            if (memcmp(g1.data(), g2.data(), g1.size())) { fail++; printf("PA fail nBlkX=%d par=%d sh=%d\\n", nBlkX, par, sh); }
            cnt++;
        }
        printf("Part A analyze_sad_par: %d cases checked\\n", cnt);
    }
    // ---- Part B (#7): merge_static i16 vs scalar (c in [0,128]) ----
    {
        const int widths[] = { 1, 3, 5, 9, 16, 33, 64, 100 };
        int cnt = 0;
        for (int wi = 0; wi < 8; ++wi) for (int hi = 0; hi < 3; ++hi) for (int cmax = 0; cmax < 2; ++cmax) {
            int width = widths[wi], height = 5 + hi, pitch = width + 7;
            std::vector<uint8_t> s60((size_t)pitch * height), s30((size_t)pitch * height), fl((size_t)pitch * height), d1((size_t)pitch * height), d2((size_t)pitch * height), d3((size_t)pitch * height);
            int ccap = cmax ? 128 : 100;   // also test below the boundary
            for (size_t i = 0; i < s60.size(); ++i) { s60[i] = rnd() & 0xFF; s30[i] = rnd() & 0xFF; fl[i] = rnd() % (ccap + 1); }
            merge_static_ref(d1.data(), s60.data(), s30.data(), fl.data(), width, height, pitch);
            merge_static_i16(d2.data(), s60.data(), s30.data(), fl.data(), width, height, pitch);
            merge_static_cur(d3.data(), s60.data(), s30.data(), fl.data(), width, height, pitch);
            if (memcmp(d1.data(), d2.data(), d1.size()) || memcmp(d1.data(), d3.data(), d1.size())) { fail++; printf("PB fail w=%d h=%d cmax=%d\\n", width, height, ccap); }
            cnt++;
        }
        printf("Part B merge_static i16: %d cases checked\\n", cnt);
    }
    // ---- Part C (#4+#5): single-pass unified analyze vs scalar ----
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
            if (par) { scalar_analyze(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, true); analyze_sad_uni<true>(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift); }
            else     { scalar_analyze(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, false); analyze_sad_uni<false>(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift); }
            if (memcmp(g1.data(), g2.data(), g1.size())) { fail++; printf("PC fail nBlkX=%d par=%d sh=%d\\n", nBlkX, par, sh); }
            cnt++;
        }
        printf("Part C analyze_sad_uni: %d cases checked\\n", cnt);
    }
    // ---- bench ----
    {
        double c1, n1, c3, n3;
        // cur is the r024 two-pass form with runtime parity; new is templated
        bench_now("A cur (2pass runtime par)", analyze_sad, &c1);
        bench_now("A new (2pass templated)", par_wrap_t, &n1);
        bench_now("C new (uni alignr)", uni_wrap_t, &c3);
        (void)n3;
        printf("A: %.2fx  C-vs-A-new: %.2fx\\n", c1 / n1, n1 / c3);
        double m1, m2;
        bench_merge("B cur (i32)", merge_static_cur, &m1);
        bench_merge("B new (i16)", merge_static_i16, &m2);
        printf("B: %.2fx\\n", m1 / m2);
    }
    printf(fail ? "R029 FAILED\\n" : "R029 ALL PASS\\n");
    return fail ? 1 : 0;
}

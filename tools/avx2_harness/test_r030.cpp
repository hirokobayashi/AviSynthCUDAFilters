// test_r030.cpp - TDD tests for r030: analyze_frame pack-based SIMD store epilogue
// (replaces 32 extract_epi64 + 32 scalar store_block with 2x16B linear storeu),
// plus _mm256_zeroupper() at kernel exit (punch list #5).
// Scalar references: verbatim from CombingAnalyze.cu (block logic).
// Build (WSL): g++ -O2 -mavx2 -mpopcnt -o test_r030 test_r030.cpp
// Run:         ./test_r030          (functional + timing)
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
typedef uint32_t u32g;
static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static inline uint64_t rnd() {
    g_state ^= g_state << 13; g_state ^= g_state >> 7; g_state ^= g_state << 17;
    return g_state;
}

// ============================================================
// scalar reference (verbatim block logic from CombingAnalyze.cu)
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
    int pitch, int bx, int by, int shift, bool parity) {
    int sum[4] = { 0, 0, 0, 0 };
    for (int tx = 0; tx < DC_BLOCK_SIZE; ++tx) {
        int x = bx * DC_OVERLAP + tx, y = by * DC_OVERLAP;
        int tmp = calc_combe_ref(f0[x + (y+0)*pitch], f0[x + (y+1)*pitch], f0[x + (y+2)*pitch], f0[x + (y+3)*pitch],
                                 f0[x + (y+4)*pitch], f0[x + (y+5)*pitch], f0[x + (y+6)*pitch], f0[x + (y+7)*pitch]);
        if (parity) sum[0] += tmp; else sum[2] += tmp;
        if (parity)
            sum[2] += calc_combe_ref(f1[x + (y+0)*pitch], f0[x + (y+1)*pitch], f1[x + (y+2)*pitch], f0[x + (y+3)*pitch],
                                    f1[x + (y+4)*pitch], f0[x + (y+5)*pitch], f1[x + (y+6)*pitch], f0[x + (y+7)*pitch]);
        else
            sum[0] += calc_combe_ref(f0[x + (y+0)*pitch], f1[x + (y+1)*pitch], f0[x + (y+2)*pitch], f1[x + (y+3)*pitch],
                                    f0[x + (y+4)*pitch], f1[x + (y+5)*pitch], f0[x + (y+6)*pitch], f1[x + (y+7)*pitch]);
        sum[1] += calc_diff_ref(f0[x + (y+0)*pitch], f1[x + (y+0)*pitch], f0[x + (y+2)*pitch], f1[x + (y+2)*pitch],
                                f0[x + (y+4)*pitch], f1[x + (y+4)*pitch], f0[x + (y+6)*pitch], f1[x + (y+6)*pitch]);
        sum[3] += calc_diff_ref(f0[x + (y+1)*pitch], f1[x + (y+1)*pitch], f0[x + (y+3)*pitch], f1[x + (y+3)*pitch],
                                f0[x + (y+5)*pitch], f1[x + (y+5)*pitch], f0[x + (y+7)*pitch], f1[x + (y+7)*pitch]);
    }
    store_block(flag, fpitch, bx, by, shift, sum[0], sum[1], sum[2], sum[3]);
}
static void scalar_analyze(uint8_t* flag, int fpitch, const uint8_t* f0, const uint8_t* f1,
    int pitch, int nBlkX, int nBlkY, int shift, bool parity) {
    for (int by = 0; by < nBlkY - 1; ++by)
        for (int bx = 0; bx <= nBlkX - 2; ++bx)
            block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, parity);
}

// ============================================================
// SAD helpers (r024-r029 lineage)
// ============================================================
static inline __m256i amt_sad2(__m256i a, __m256i b) { return _mm256_sad_epu8(a, b); }
static inline __m256i combe32_sad(__m256i L0, __m256i L1, __m256i L2, __m256i L3,
                                  __m256i L4, __m256i L5, __m256i L6, __m256i L7) {
    __m256i pos = _mm256_add_epi64(amt_sad2(L1, L2), amt_sad2(L2, L3));
    pos = _mm256_add_epi64(pos, amt_sad2(L3, L4));
    pos = _mm256_add_epi64(pos, amt_sad2(L4, L5));
    pos = _mm256_add_epi64(pos, amt_sad2(L5, L6));
    pos = _mm256_add_epi64(pos, amt_sad2(L0, L7));
    __m256i neg = _mm256_add_epi64(amt_sad2(L0, L2), amt_sad2(L2, L4));
    neg = _mm256_add_epi64(neg, amt_sad2(L4, L6));
    neg = _mm256_add_epi64(neg, amt_sad2(L1, L3));
    neg = _mm256_add_epi64(neg, amt_sad2(L3, L5));
    neg = _mm256_add_epi64(neg, amt_sad2(L5, L7));
    return _mm256_sub_epi64(pos, neg);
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

// ============================================================
// r030: pack-based SIMD store epilogue for one 8-block band
//   8 result vectors (qword lanes, low dword = block value) ->
//   vpermd compaction -> srai -> dword interleaves -> packs/packus ->
//   2x16B linear storeu.  clamp255(v>>8) is exact through the
//   packs(signed)-then-packus(unsigned) saturation pair:
//   v<0 -> negative i16 -> 0u8;  v>255 -> >=255 path -> 255u8.
// ============================================================
template<bool PARITY>
static inline void store_band8(uint8_t* flag, int fpitch, int bx, int by, int shift,
                               __m256i cA, __m256i cB, __m256i dT, __m256i dB,
                               __m256i cAs, __m256i cBs, __m256i dTs, __m256i dBs) {
    // compact the 4 active dwords (per-qword low dword, blocks bx,bx+2,bx+4,bx+6) to lo128
    const __m256i idx = _mm256_setr_epi32(0, 2, 4, 6, 7, 7, 7, 7);
    __m256i va = _mm256_srai_epi32(_mm256_permutevar8x32_epi32(cA, idx), 8);
    __m256i vb = _mm256_srai_epi32(_mm256_permutevar8x32_epi32(cB, idx), 8);
    __m256i vt = _mm256_srai_epi32(_mm256_permutevar8x32_epi32(dT, idx), 8);
    __m256i vu = _mm256_srai_epi32(_mm256_permutevar8x32_epi32(dB, idx), 8);
    __m256i vas = _mm256_srai_epi32(_mm256_permutevar8x32_epi32(cAs, idx), 8);
    __m256i vbs = _mm256_srai_epi32(_mm256_permutevar8x32_epi32(cBs, idx), 8);
    __m256i vts = _mm256_srai_epi32(_mm256_permutevar8x32_epi32(dTs, idx), 8);
    __m256i vus = _mm256_srai_epi32(_mm256_permutevar8x32_epi32(dBs, idx), 8);
    // even/odd dword interleave -> block order (lo = b0..b3, hi = b4..b7)
    __m128i s0e = _mm256_castsi256_si128(PARITY ? va : vb), s0o = _mm256_castsi256_si128(PARITY ? vas : vbs);
    __m128i s2e = _mm256_castsi256_si128(PARITY ? vb : va), s2o = _mm256_castsi256_si128(PARITY ? vbs : vas);
    __m128i s1e = _mm256_castsi256_si128(vt), s1o = _mm256_castsi256_si128(vts);
    __m128i s3e = _mm256_castsi256_si128(vu), s3o = _mm256_castsi256_si128(vus);
    __m128i s0lo = _mm_unpacklo_epi32(s0e, s0o), s0hi = _mm_unpackhi_epi32(s0e, s0o);
    __m128i s1lo = _mm_unpacklo_epi32(s1e, s1o), s1hi = _mm_unpackhi_epi32(s1e, s1o);
    __m128i s2lo = _mm_unpacklo_epi32(s2e, s2o), s2hi = _mm_unpackhi_epi32(s2e, s2o);
    __m128i s3lo = _mm_unpacklo_epi32(s3e, s3o), s3hi = _mm_unpackhi_epi32(s3e, s3o);
    // (s0,s1) pair interleave per row: unpacklo = b0,b1, unpackhi = b2,b3
    __m128i r0a = _mm_unpacklo_epi32(s0lo, s1lo), r0b = _mm_unpackhi_epi32(s0lo, s1lo);
    __m128i r0c = _mm_unpacklo_epi32(s0hi, s1hi), r0d = _mm_unpackhi_epi32(s0hi, s1hi);
    __m128i r1a = _mm_unpacklo_epi32(s2lo, s3lo), r1b = _mm_unpackhi_epi32(s2lo, s3lo);
    __m128i r1c = _mm_unpacklo_epi32(s2hi, s3hi), r1d = _mm_unpackhi_epi32(s2hi, s3hi);
    // i32 -> i16 (signed sat, negatives survive) -> u8 (unsigned sat = clamp255)
    __m128i row0 = _mm_packus_epi16(_mm_packs_epi32(r0a, r0b), _mm_packs_epi32(r0c, r0d));
    __m128i row1 = _mm_packus_epi16(_mm_packs_epi32(r1a, r1b), _mm_packs_epi32(r1c, r1d));
    uint8_t* p0 = flag + (size_t)(2 * (by + 1) + 0) * fpitch + (bx + 1) * 2 + shift;
    uint8_t* p1 = flag + (size_t)(2 * (by + 1) + 1) * fpitch + (bx + 1) * 2 + shift;
    _mm_storeu_si128((__m128i*)p0, row0);
    _mm_storeu_si128((__m128i*)p1, row1);
}

// r029 kernel (cur): uni single-pass, extract-based stores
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
                int s0e0 = PARITY ? Ae0 : Be0, s2e0 = PARITY ? Be0 : Ae0;
                int s0e1 = PARITY ? Ae1 : Be1, s2e1 = PARITY ? Be1 : Ae1;
                int s0e2 = PARITY ? Ae2 : Be2, s2e2 = PARITY ? Be2 : Ae2;
                int s0e3 = PARITY ? Ae3 : Be3, s2e3 = PARITY ? Be3 : Ae3;
                store_block(flag, fpitch, bx,     by, shift, s0e0, Te0, s2e0, Ue0);
                store_block(flag, fpitch, bx + 2, by, shift, s0e1, Te1, s2e1, Ue1);
                store_block(flag, fpitch, bx + 4, by, shift, s0e2, Te2, s2e2, Ue2);
                store_block(flag, fpitch, bx + 6, by, shift, s0e3, Te3, s2e3, Ue3);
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

// r030 kernel (new): same SAD body, pack-based store epilogue
template<bool PARITY>
static void analyze_sad_r030(uint8_t* flag, int fpitch, const uint8_t* f0, const uint8_t* f1, int pitch,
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
                __m256i cA = combe32_sad(A0[0], A0[1], A0[2], A0[3], A0[4], A0[5], A0[6], A0[7]);
                __m256i I0[8];
                for (int k = 0; k < 8; ++k)
                    I0[k] = (k % 2 == 0) ? (PARITY ? A1[k] : A0[k]) : (PARITY ? A0[k] : A1[k]);
                __m256i cB = combe32_sad(I0[0], I0[1], I0[2], I0[3], I0[4], I0[5], I0[6], I0[7]);
                __m256i dT = diff32_sad(A0[0], A1[0], A0[2], A1[2], A0[4], A1[4], A0[6], A1[6]);
                __m256i dB = diff32_sad(A0[1], A1[1], A0[3], A1[3], A0[5], A1[5], A0[7], A1[7]);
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
                store_band8<PARITY>(flag, fpitch, bx, by, shift, cA, cB, dT, dB, cAs, cBs, dTs, dBs);
                bx += 8;
                if (bx + 7 > nBlkX - 2) break;
                for (int k = 0; k < 8; ++k) { A0[k] = B0[k]; A1[k] = B1[k]; }
            }
        }
        for (; bx <= nBlkX - 2; ++bx)
            block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, PARITY);
    }
    _mm256_zeroupper();
}

// wrappers for the bench fn-pointer signature
static void uni_wrap(uint8_t* f, int fp, const uint8_t* a, const uint8_t* b, int p, int nx, int ny, int s, bool par) {
    if (par) analyze_sad_uni<true>(f, fp, a, b, p, nx, ny, s); else analyze_sad_uni<false>(f, fp, a, b, p, nx, ny, s);
}
static void r030_wrap(uint8_t* f, int fp, const uint8_t* a, const uint8_t* b, int p, int nx, int ny, int s, bool par) {
    if (par) analyze_sad_r030<true>(f, fp, a, b, p, nx, ny, s); else analyze_sad_r030<false>(f, fp, a, b, p, nx, ny, s);
}

// ============================================================
// bench
// ============================================================
static void bench_now(const char* name, void(*fn)(uint8_t*, int, const uint8_t*, const uint8_t*, int, int, int, int, bool), double* out) {
    int nBlkX = 180, nBlkY = 68;
    int W = nBlkX * 4 + 80, H = nBlkY * 4 + 16, pitch = W + 13;
    std::vector<uint8_t> f0((size_t)pitch * H), f1((size_t)pitch * H);
    for (size_t i = 0; i < f0.size(); ++i) { f0[i] = rnd() & 0xFF; f1[i] = rnd() & 0xFF; }
    int fpitch = nBlkX * 2 + 4;
    std::vector<uint8_t> g((size_t)fpitch * (nBlkY * 2 + 4));
    const uint8_t* s0 = f0.data() + 8 * pitch + 8, * s1 = f1.data() + 8 * pitch + 8;
    fn(g.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, 0, true);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 12; ++r) fn(g.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, 0, true);
    auto t1 = std::chrono::steady_clock::now();
    *out = std::chrono::duration<double, std::milli>(t1 - t0).count() / 12.0;
    printf("%s: %.3f ms\n", name, *out);
}

int main() {
    int fail = 0;
    // ---- Part A: r030 vs scalar (nBlkX sweep x parity x shift) ----
    {
        const int nBlkXs[] = { 8, 9, 10, 15, 16, 17, 23, 31 };
        int cnt = 0;
        for (int ni = 0; ni < 8; ++ni) for (int par = 0; par < 2; ++par) for (int sh = 0; sh < 3; ++sh) {
            int nBlkX = nBlkXs[ni], nBlkY = 7, shift = sh;
            int W = (nBlkX * 4 + 16), H = nBlkY * 4 + 16, pitch = W + 13;
            std::vector<uint8_t> f0((size_t)pitch * H), f1((size_t)pitch * H);
            for (size_t i = 0; i < f0.size(); ++i) { f0[i] = (uint8_t)(rnd() & 0xFF); f1[i] = (uint8_t)(rnd() & 0xFF); }
            int fpitch = nBlkX * 2 + 4;
            std::vector<uint8_t> g1((size_t)fpitch * (nBlkY * 2 + 4), 0xAB), g2(g1.size(), 0xAB);
            if (par) { scalar_analyze(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, true); analyze_sad_r030<true>(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift); }
            else     { scalar_analyze(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, false); analyze_sad_r030<false>(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift); }
            if (memcmp(g1.data(), g2.data(), g1.size())) {
                fail++;
                printf("PA fail nBlkX=%d par=%d sh=%d\n", nBlkX, par, sh);
                for (size_t i = 0; i < g1.size(); ++i) if (g1[i] != g2[i]) { printf("  first diff @%zu: sc=%d new=%d\n", i, g1[i], g2[i]); break; }
            }
            cnt++;
        }
        printf("Part A r030 vs scalar: %d cases checked\n", cnt);
    }
    // ---- Part A2: clamp-path extreme patterns (negative / >255 / both) ----
    {
        const int nBlkX = 24, nBlkY = 7, shift = 0;
        int W = (nBlkX * 4 + 16), H = nBlkY * 4 + 16, pitch = W + 13;
        int fpitch = nBlkX * 2 + 4;
        int cnt = 0;
        // pattern 0: sawtooth rows -> large diff sums (>255 path)
        // pattern 1: identical f0/f1 rows with inverted gradient -> negative combe path
        // pattern 2: alternating 0/255 (checker) -> combe extremes
        for (int pat = 0; pat < 3; ++pat) {
            std::vector<uint8_t> f0((size_t)pitch * H), f1((size_t)pitch * H);
            for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
                size_t i = (size_t)y * pitch + x;
                if (pat == 0) { f0[i] = (uint8_t)(x * 11); f1[i] = (uint8_t)(255 - x * 7); }
                else if (pat == 1) { f0[i] = (uint8_t)(255 - y * 13); f1[i] = f0[i]; }
                else { f0[i] = (uint8_t)(((x + y) & 1) ? 255 : 0); f1[i] = (uint8_t)(((x + y) & 1) ? 0 : 255); }
            }
            std::vector<uint8_t> g1((size_t)fpitch * (nBlkY * 2 + 4), 0xAB), g2(g1.size(), 0xAB);
            scalar_analyze(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift, true);
            analyze_sad_r030<true>(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift);
            if (memcmp(g1.data(), g2.data(), g1.size())) {
                fail++;
                printf("PA2 fail pat=%d\n", pat);
                for (size_t i = 0; i < g1.size(); ++i) if (g1[i] != g2[i]) { printf("  first diff @%zu: sc=%d new=%d\n", i, g1[i], g2[i]); break; }
            }
            cnt++;
        }
        printf("Part A2 extreme patterns: %d cases checked\n", cnt);
    }
    // ---- Part B: r029 uni (cur) vs r030 (new) output equivalence ----
    {
        const int nBlkXs[] = { 8, 9, 10, 15, 16, 17, 23, 31 };
        int cnt = 0;
        for (int ni = 0; ni < 8; ++ni) for (int par = 0; par < 2; ++par) for (int sh = 0; sh < 3; ++sh) {
            int nBlkX = nBlkXs[ni], nBlkY = 7, shift = sh;
            int W = (nBlkX * 4 + 16), H = nBlkY * 4 + 16, pitch = W + 13;
            std::vector<uint8_t> f0((size_t)pitch * H), f1((size_t)pitch * H);
            for (size_t i = 0; i < f0.size(); ++i) { f0[i] = (uint8_t)(rnd() & 0xFF); f1[i] = (uint8_t)(rnd() & 0xFF); }
            int fpitch = nBlkX * 2 + 4;
            std::vector<uint8_t> g1((size_t)fpitch * (nBlkY * 2 + 4), 0xAB), g2(g1.size(), 0xAB);
            if (par) { analyze_sad_uni<true>(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift); analyze_sad_r030<true>(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift); }
            else     { analyze_sad_uni<false>(g1.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift); analyze_sad_r030<false>(g2.data(), fpitch, f0.data() + 8 * pitch + 8, f1.data() + 8 * pitch + 8, pitch, nBlkX, nBlkY, shift); }
            if (memcmp(g1.data(), g2.data(), g1.size())) { fail++; printf("PB fail nBlkX=%d par=%d sh=%d\n", nBlkX, par, sh); }
            cnt++;
        }
        printf("Part B r029uni vs r030 equivalence: %d cases checked\n", cnt);
    }
    // ---- bench ----
    {
        double c1, n1;
        bench_now("cur (r029 uni, extract+scalar store)", uni_wrap, &c1);
        bench_now("new (r030, pack epilogue)", r030_wrap, &n1);
        printf("r030-vs-cur: %.2fx\n", c1 / n1);
    }
    printf(fail ? "R030 FAILED\n" : "R030 ALL PASS\n");
    return fail ? 1 : 0;
}

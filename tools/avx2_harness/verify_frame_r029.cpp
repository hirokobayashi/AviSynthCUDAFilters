#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <vector>
#include <type_traits>
struct uchar2x { uint8_t x, y; };
#define __forceinline inline
#define DC_OVERLAP 4
#define DC_BLOCK_SIZE 8
template<typename T> static T clamp(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }
template<typename T> static int absdiff(T a, T b) { return (int)(a > b ? a - b : b - a); }
#define __host__
#define __device__
template <typename pixel_t>
__host__ __device__ int calc_combe(
    pixel_t L0, pixel_t L1, pixel_t L2, pixel_t L3,
    pixel_t L4, pixel_t L5, pixel_t L6, pixel_t L7) {
    auto diff8 = absdiff(L0, L7);
    auto diffT = absdiff(L0, L1) + absdiff(L1, L2) + absdiff(L2, L3) + absdiff(L3, L4) + absdiff(L4, L5) + absdiff(L5, L6) + absdiff(L6, L7) - diff8;
    auto diffE = absdiff(L0, L2) + absdiff(L2, L4) + absdiff(L4, L6) + absdiff(L6, L7) - diff8;
    auto diffO = absdiff(L0, L1) + absdiff(L1, L3) + absdiff(L3, L5) + absdiff(L5, L7) - diff8;
    return diffT - diffE - diffO;
}
template <typename pixel_t>
__host__ __device__ int calc_diff(
    pixel_t L00, pixel_t L10, pixel_t L01, pixel_t L11,
    pixel_t L02, pixel_t L12, pixel_t L03, pixel_t L13) {
    return absdiff(L00, L10) + absdiff(L01, L11) + absdiff(L02, L12) + absdiff(L03, L13);
}
static __forceinline __m256i amt_combe32_sad(__m256i L0, __m256i L1, __m256i L2, __m256i L3,
                                              __m256i L4, __m256i L5, __m256i L6, __m256i L7) {
    __m256i pos = _mm256_add_epi64(_mm256_sad_epu8(L1, L2), _mm256_sad_epu8(L2, L3));
    pos = _mm256_add_epi64(pos, _mm256_sad_epu8(L3, L4));
    pos = _mm256_add_epi64(pos, _mm256_sad_epu8(L4, L5));
    pos = _mm256_add_epi64(pos, _mm256_sad_epu8(L5, L6));
    pos = _mm256_add_epi64(pos, _mm256_sad_epu8(L0, L7));   // ends
    __m256i neg = _mm256_add_epi64(_mm256_sad_epu8(L0, L2), _mm256_sad_epu8(L2, L4));
    neg = _mm256_add_epi64(neg, _mm256_sad_epu8(L4, L6));
    neg = _mm256_add_epi64(neg, _mm256_sad_epu8(L1, L3));
    neg = _mm256_add_epi64(neg, _mm256_sad_epu8(L3, L5));
    neg = _mm256_add_epi64(neg, _mm256_sad_epu8(L5, L7));
    return _mm256_sub_epi64(pos, neg);
}
static __forceinline __m256i amt_diff32_sad(__m256i a0, __m256i b0, __m256i a1, __m256i b1,
                                            __m256i a2, __m256i b2, __m256i a3, __m256i b3) {
    __m256i t = _mm256_add_epi64(_mm256_sad_epu8(a0, b0), _mm256_sad_epu8(a1, b1));
    t = _mm256_add_epi64(t, _mm256_sad_epu8(a2, b2));
    t = _mm256_add_epi64(t, _mm256_sad_epu8(a3, b3));
    return t;
}
static __forceinline uint8_t amt_clamp255(int v) { return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v)); }

static __forceinline int amt_lane32(__m256i v, int i) {
    // all 4 lanes extracted unconditionally; the compiler selects without branching
    const uint64_t q[4] = { (uint64_t)_mm256_extract_epi64(v, 0), (uint64_t)_mm256_extract_epi64(v, 1),
                            (uint64_t)_mm256_extract_epi64(v, 2), (uint64_t)_mm256_extract_epi64(v, 3) };
    return (int)(uint32_t)q[i];
}
static __forceinline void amt_store_block(uchar2x* flag, int fpitch, int bx, int by,
                                          int shift, int s0, int s1, int s2, int s3) {
    uint8_t* r0 = (uint8_t*)flag + ((bx + 1) + (2 * (by + 1) + 0) * fpitch) * 2;
    uint8_t* r1 = (uint8_t*)flag + ((bx + 1) + (2 * (by + 1) + 1) * fpitch) * 2;
    r0[0] = amt_clamp255(s0 >> shift); r0[1] = amt_clamp255(s1 >> shift);
    r1[0] = amt_clamp255(s2 >> shift); r1[1] = amt_clamp255(s3 >> shift);
}
static void amt_block_scalar(uchar2x* flag, int fpitch, const uint8_t* f0, const uint8_t* f1,
                             int pitch, int bx, int by, int shift, bool parity) {
            int sum[4] = { 0 };
            for (int tx = 0; tx < DC_BLOCK_SIZE; ++tx) {
        int x = bx * DC_OVERLAP + tx;
        int y = by * DC_OVERLAP;
        int tmp = calc_combe(f0[x + (y + 0) * pitch], f0[x + (y + 1) * pitch],
                             f0[x + (y + 2) * pitch], f0[x + (y + 3) * pitch],
                             f0[x + (y + 4) * pitch], f0[x + (y + 5) * pitch],
                             f0[x + (y + 6) * pitch], f0[x + (y + 7) * pitch]);
        if (parity) sum[0] += tmp; else sum[2] += tmp;
        if (parity)
            sum[2] += calc_combe(f1[x + (y + 0) * pitch], f0[x + (y + 1) * pitch],
                                 f1[x + (y + 2) * pitch], f0[x + (y + 3) * pitch],
                                 f1[x + (y + 4) * pitch], f0[x + (y + 5) * pitch],
                                 f1[x + (y + 6) * pitch], f0[x + (y + 7) * pitch]);
        else
            sum[0] += calc_combe(f0[x + (y + 0) * pitch], f1[x + (y + 1) * pitch],
                                 f0[x + (y + 2) * pitch], f1[x + (y + 3) * pitch],
                                 f0[x + (y + 4) * pitch], f1[x + (y + 5) * pitch],
                                 f0[x + (y + 6) * pitch], f1[x + (y + 7) * pitch]);
        sum[1] += calc_diff(f0[x + (y + 0) * pitch], f1[x + (y + 0) * pitch],
                            f0[x + (y + 2) * pitch], f1[x + (y + 2) * pitch],
                            f0[x + (y + 4) * pitch], f1[x + (y + 4) * pitch],
                            f0[x + (y + 6) * pitch], f1[x + (y + 6) * pitch]);
        sum[3] += calc_diff(f0[x + (y + 1) * pitch], f1[x + (y + 1) * pitch],
                            f0[x + (y + 3) * pitch], f1[x + (y + 3) * pitch],
                            f0[x + (y + 5) * pitch], f1[x + (y + 5) * pitch],
                            f0[x + (y + 7) * pitch], f1[x + (y + 7) * pitch]);
    }
    amt_store_block(flag, fpitch, bx, by, shift, sum[0], sum[1], sum[2], sum[3]);
}
// r029: single-pass unified analyze (parity templated + chunk rotation).
// Even blocks {bx, bx+2, bx+4, bx+6} come from chunk A = [x0, x0+32).
// Odd blocks {bx+1, bx+3, bx+5, bx+7} come from the 4-byte-shifted window
// [x0+4, x0+36), built with 2 ops per row: L = permute2x128(A, B, 0x21)
// (L.lo = A.hi, L.hi = B.lo) then alignr(L, A, 4) = A.lo[4:16]++A.hi[0:4]
// in lane0 and A.hi[4:16]++B.lo[0:4] in lane1 = contiguous [x0+4, x0+36).
// B = next chunk [x0+32, x0+64) is carried to the next iteration as the new A,
// halving the band's load traffic. On the LAST iteration B is loaded as the
// 4 bytes [x0+32, x0+36) only (the only B bytes alignr consumes), matching the
// old pass-1 read extent exactly. Functional test: test_r029 Part C (48 cases).
template<bool PARITY>
static void amt_analyze_frame_avx2(uchar2x* flag, int fpitch,
    const uint8_t* f0, const uint8_t* f1, int pitch, int nBlkX, int nBlkY, int shift) {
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
                bool hasNext = (bx + 8 + 7 <= nBlkX - 2);
                __m256i B0[8], B1[8];
                for (int k = 0; k < 8; ++k) {
                    if (hasNext) {
                        B0[k] = _mm256_loadu_si256((const __m256i*)(f0 + (size_t)(y + k) * pitch + x0 + 32));
                        B1[k] = _mm256_loadu_si256((const __m256i*)(f1 + (size_t)(y + k) * pitch + x0 + 32));
                    } else {
                        // last iteration: only [x0+32, x0+36) is consumed by alignr
                        B0[k] = _mm256_castsi128_si256(_mm_cvtsi32_si128(*(const int*)(f0 + (size_t)(y + k) * pitch + x0 + 32)));
                        B1[k] = _mm256_castsi128_si256(_mm_cvtsi32_si128(*(const int*)(f1 + (size_t)(y + k) * pitch + x0 + 32)));
                    }
                }
                // even group from A: lanes 0..3 = blocks bx, bx+2, bx+4, bx+6
                __m256i cA = amt_combe32_sad(A0[0], A0[1], A0[2], A0[3], A0[4], A0[5], A0[6], A0[7]);
                __m256i I0[8];
                for (int k = 0; k < 8; ++k)
                    I0[k] = (k % 2 == 0) ? (PARITY ? A1[k] : A0[k]) : (PARITY ? A0[k] : A1[k]);
                __m256i cB = amt_combe32_sad(I0[0], I0[1], I0[2], I0[3], I0[4], I0[5], I0[6], I0[7]);
                __m256i dT = amt_diff32_sad(A0[0], A1[0], A0[2], A1[2], A0[4], A1[4], A0[6], A1[6]);
                __m256i dB = amt_diff32_sad(A0[1], A1[1], A0[3], A1[3], A0[5], A1[5], A0[7], A1[7]);
                int A_bx = amt_lane32(cA, 0), A_bx2 = amt_lane32(cA, 1), A_bx4 = amt_lane32(cA, 2), A_bx6 = amt_lane32(cA, 3);
                int B_bx = amt_lane32(cB, 0), B_bx2 = amt_lane32(cB, 1), B_bx4 = amt_lane32(cB, 2), B_bx6 = amt_lane32(cB, 3);
                int T0 = amt_lane32(dT, 0), T1 = amt_lane32(dT, 1), T2 = amt_lane32(dT, 2), T3 = amt_lane32(dT, 3);
                int U0 = amt_lane32(dB, 0), U1 = amt_lane32(dB, 1), U2 = amt_lane32(dB, 2), U3 = amt_lane32(dB, 3);
                // sum0 (top combe): parity? cA : cB ; sum2 (bottom combe): parity? cB : cA
                int s0_0 = PARITY ? A_bx  : B_bx,   s2_0 = PARITY ? B_bx  : A_bx;
                int s0_1 = PARITY ? A_bx2 : B_bx2,  s2_1 = PARITY ? B_bx2 : A_bx2;
                int s0_2 = PARITY ? A_bx4 : B_bx4,  s2_2 = PARITY ? B_bx4 : A_bx4;
                int s0_3 = PARITY ? A_bx6 : B_bx6,  s2_3 = PARITY ? B_bx6 : A_bx6;
                amt_store_block(flag, fpitch, bx,     by, shift, s0_0, T0, s2_0, U0);
                amt_store_block(flag, fpitch, bx + 2, by, shift, s0_1, T1, s2_1, U1);
                amt_store_block(flag, fpitch, bx + 4, by, shift, s0_2, T2, s2_2, U2);
                amt_store_block(flag, fpitch, bx + 6, by, shift, s0_3, T3, s2_3, U3);
                // odd group from S = alignr(permute2x128(A, B, 0x21), A, 4) = [x0+4, x0+36)
                __m256i S0[8], S1[8];
                for (int k = 0; k < 8; ++k) {
                    __m256i L0 = _mm256_permute2x128_si256(A0[k], B0[k], 0x21);
                    __m256i L1 = _mm256_permute2x128_si256(A1[k], B1[k], 0x21);
                    S0[k] = _mm256_alignr_epi8(L0, A0[k], 4);
                    S1[k] = _mm256_alignr_epi8(L1, A1[k], 4);
                }
                __m256i cAs = amt_combe32_sad(S0[0], S0[1], S0[2], S0[3], S0[4], S0[5], S0[6], S0[7]);
                __m256i I1[8];
                for (int k = 0; k < 8; ++k)
                    I1[k] = (k % 2 == 0) ? (PARITY ? S1[k] : S0[k]) : (PARITY ? S0[k] : S1[k]);
                __m256i cBs = amt_combe32_sad(I1[0], I1[1], I1[2], I1[3], I1[4], I1[5], I1[6], I1[7]);
                __m256i dTs = amt_diff32_sad(S0[0], S1[0], S0[2], S1[2], S0[4], S1[4], S0[6], S1[6]);
                __m256i dBs = amt_diff32_sad(S0[1], S1[1], S0[3], S1[3], S0[5], S1[5], S0[7], S1[7]);
                int Ao0 = amt_lane32(cAs, 0), Ao1 = amt_lane32(cAs, 1), Ao2 = amt_lane32(cAs, 2), Ao3 = amt_lane32(cAs, 3);
                int Bo0 = amt_lane32(cBs, 0), Bo1 = amt_lane32(cBs, 1), Bo2 = amt_lane32(cBs, 2), Bo3 = amt_lane32(cBs, 3);
                int To0 = amt_lane32(dTs, 0), To1 = amt_lane32(dTs, 1), To2 = amt_lane32(dTs, 2), To3 = amt_lane32(dTs, 3);
                int Uo0 = amt_lane32(dBs, 0), Uo1 = amt_lane32(dBs, 1), Uo2 = amt_lane32(dBs, 2), Uo3 = amt_lane32(dBs, 3);
                int r0_0 = PARITY ? Ao0 : Bo0, r2_0 = PARITY ? Bo0 : Ao0;
                int r0_1 = PARITY ? Ao1 : Bo1, r2_1 = PARITY ? Bo1 : Ao1;
                int r0_2 = PARITY ? Ao2 : Bo2, r2_2 = PARITY ? Bo2 : Ao2;
                int r0_3 = PARITY ? Ao3 : Bo3, r2_3 = PARITY ? Bo3 : Ao3;
                amt_store_block(flag, fpitch, bx + 1, by, shift, r0_0, To0, r2_0, Uo0);
                amt_store_block(flag, fpitch, bx + 3, by, shift, r0_1, To1, r2_1, Uo1);
                amt_store_block(flag, fpitch, bx + 5, by, shift, r0_2, To2, r2_2, Uo2);
                amt_store_block(flag, fpitch, bx + 7, by, shift, r0_3, To3, r2_3, Uo3);
                bx += 8;
                if (bx + 7 > nBlkX - 2) break;
                for (int k = 0; k < 8; ++k) { A0[k] = B0[k]; A1[k] = B1[k]; }
            }
        }
        // unified tail: both parities of blocks (bx += 1, not the old 2-step)
        for (; bx <= nBlkX - 2; ++bx)
            amt_block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, PARITY);
    }
}
// ---- scalar reference (verbatim cpu_analyze_frame non-AVX2 body) ----
template<typename pixel_t, bool parity>
void cpu_analyze_frame_ref(uchar2x* __restrict flag, int fpitch,
    const pixel_t* __restrict f0, const pixel_t* __restrict f1,
    int pitch, int nBlkX, int nBlkY, int shift) {
    for (int by = 0; by < nBlkY - 1; ++by) {
        for (int bx = 0; bx < nBlkX - 1; ++bx) {
            int sum[4] = { 0 };
            for (int tx = 0; tx < DC_BLOCK_SIZE; ++tx) {
                int x = bx * DC_OVERLAP + tx;
                int y = by * DC_OVERLAP;

                {
                    auto T00 = f0[x + (y + 0) * pitch];
                    auto B00 = f0[x + (y + 1) * pitch];
                    auto T01 = f0[x + (y + 2) * pitch];
                    auto B01 = f0[x + (y + 3) * pitch];
                    auto T02 = f0[x + (y + 4) * pitch];
                    auto B02 = f0[x + (y + 5) * pitch];
                    auto T03 = f0[x + (y + 6) * pitch];
                    auto B03 = f0[x + (y + 7) * pitch];
                    int tmp = calc_combe(T00, B00, T01, B01, T02, B02, T03, B03);
                    if (parity) { // TFF
                        // top
                        sum[0] += tmp;
                    } else { // BFF
                        // bottom
                        sum[2] += tmp;
                    }
                }

                if (parity) { // TFF: B0 <-> T1
                    auto T10 = f1[x + (y + 0) * pitch];
                    auto B00 = f0[x + (y + 1) * pitch];
                    auto T11 = f1[x + (y + 2) * pitch];
                    auto B01 = f0[x + (y + 3) * pitch];
                    auto T12 = f1[x + (y + 4) * pitch];
                    auto B02 = f0[x + (y + 5) * pitch];
                    auto T13 = f1[x + (y + 6) * pitch];
                    auto B03 = f0[x + (y + 7) * pitch];
                    // bottom
                    sum[2] += calc_combe(T10, B00, T11, B01, T12, B02, T13, B03);
                } else { // BFF: T0 <-> B1
                    auto T00 = f0[x + (y + 0) * pitch];
                    auto B10 = f1[x + (y + 1) * pitch];
                    auto T01 = f0[x + (y + 2) * pitch];
                    auto B11 = f1[x + (y + 3) * pitch];
                    auto T02 = f0[x + (y + 4) * pitch];
                    auto B12 = f1[x + (y + 5) * pitch];
                    auto T03 = f0[x + (y + 6) * pitch];
                    auto B13 = f1[x + (y + 7) * pitch];
                    // top
                    sum[0] += calc_combe(T00, B10, T01, B11, T02, B12, T03, B13);
                }

                { // top
                    auto T00 = f0[x + (y + 0) * pitch];
                    auto T10 = f1[x + (y + 0) * pitch];
                    auto T01 = f0[x + (y + 2) * pitch];
                    auto T11 = f1[x + (y + 2) * pitch];
                    auto T02 = f0[x + (y + 4) * pitch];
                    auto T12 = f1[x + (y + 4) * pitch];
                    auto T03 = f0[x + (y + 6) * pitch];
                    auto T13 = f1[x + (y + 6) * pitch];
                    sum[1] += calc_diff(T00, T10, T01, T11, T02, T12, T03, T13);
                }

                { // bottom
                    auto B00 = f0[x + (y + 1) * pitch];
                    auto B10 = f1[x + (y + 1) * pitch];
                    auto B01 = f0[x + (y + 3) * pitch];
                    auto B11 = f1[x + (y + 3) * pitch];
                    auto B02 = f0[x + (y + 5) * pitch];
                    auto B12 = f1[x + (y + 5) * pitch];
                    auto B03 = f0[x + (y + 7) * pitch];
                    auto B13 = f1[x + (y + 7) * pitch];
                    sum[3] += calc_diff(B00, B10, B01, B11, B02, B12, B03, B13);
                }
            }

            flag[(bx + 1) + (2 * (by + 1) + 0) * fpitch].x = (uint8_t)clamp(sum[0] >> shift, 0, 255);
            flag[(bx + 1) + (2 * (by + 1) + 0) * fpitch].y = (uint8_t)clamp(sum[1] >> shift, 0, 255);
            flag[(bx + 1) + (2 * (by + 1) + 1) * fpitch].x = (uint8_t)clamp(sum[2] >> shift, 0, 255);
            flag[(bx + 1) + (2 * (by + 1) + 1) * fpitch].y = (uint8_t)clamp(sum[3] >> shift, 0, 255);
        }
    }
}
int main() {
    const int nBlkXs[] = { 8, 9, 10, 15, 16, 17, 23, 31, 40 };
    int bad = 0, cases = 0;
    for (int ni = 0; ni < 9; ++ni) for (int par = 0; par < 2; ++par) for (int sh = 0; sh < 2; ++sh) {
        int nBlkX = nBlkXs[ni], nBlkY = 7, shift = sh;
        int W = (nBlkX * 4 + 16), H = nBlkY * 4 + 16, pitch = W + 13;
        std::vector<uint8_t> f0((size_t)pitch * H), f1((size_t)pitch * H);
        for (size_t i = 0; i < f0.size(); ++i) { f0[i] = (uint8_t)(rand() & 0xFF); f1[i] = (uint8_t)(rand() & 0xFF); }
        int fpitch = nBlkX + 2;   // uchar2 units (fork convention)
        std::vector<uint8_t> g1((size_t)fpitch * 2 * (nBlkY * 2 + 2)), g2(g1.size());
        const uint8_t* s0 = f0.data() + 8 * pitch + 8, * s1 = f1.data() + 8 * pitch + 8;
        if (par) { cpu_analyze_frame_ref<unsigned char, true>((uchar2x*)g1.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); amt_analyze_frame_avx2<true>((uchar2x*)g2.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); }
        else     { cpu_analyze_frame_ref<unsigned char, false>((uchar2x*)g1.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); amt_analyze_frame_avx2<false>((uchar2x*)g2.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); }
        if (memcmp(g1.data(), g2.data(), g1.size())) {
            bad++;
            for (size_t i = 0; i < g1.size(); ++i) if (g1[i] != g2[i]) { printf("frame D nBlkX=%d par=%d sh=%d at %zu: ref=%d got=%d\n", nBlkX, par, sh, i, g1[i], g2[i]); break; }
        }
        cases++;
    }
    printf(bad ? "FRAME IN-TREE FAIL (%d cases)\n" : "FRAME IN-TREE PASS (%d cases)\n", cases);
    return bad ? 1 : 0;
}

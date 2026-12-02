#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <vector>
#include <type_traits>
#define __host__
#define __device__
#include "../../KFM/KFMVectorCompat.h"
bool IsAVX2Available() { return true; }
#include "../../KFM/CombingAnalyzeAVX2.cpp"
#include "../../KFM/DecombeUCFAVX2.cpp"
#include "../../KFM/KFMFilterBaseAVX2.cpp"
#include "../../KFM/MergeStaticAVX2.cpp"
struct uchar2x { uint8_t x, y; };
template<typename T> static T clamp(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }
template<typename T> static int absdiff(T a, T b) { return (int)(a > b ? a - b : b - a); }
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
        if (par) { cpu_analyze_frame_ref<unsigned char, true>((uchar2x*)g1.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); cpu_analyze_frame_avx2<true>((uint8_t*)g2.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); }
        else     { cpu_analyze_frame_ref<unsigned char, false>((uchar2x*)g1.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); cpu_analyze_frame_avx2<false>((uint8_t*)g2.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); }
        if (memcmp(g1.data(), g2.data(), g1.size())) {
            bad++;
            for (size_t i = 0; i < g1.size(); ++i) if (g1[i] != g2[i]) { printf("frame D nBlkX=%d par=%d sh=%d at %zu: ref=%d got=%d\n", nBlkX, par, sh, i, g1[i], g2[i]); break; }
        }
        cases++;
    }
    printf(bad ? "FRAME IN-TREE FAIL (%d cases)\n" : "FRAME IN-TREE PASS (%d cases)\n", cases);
    return bad ? 1 : 0;
}

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <vector>
struct uchar4x { uint8_t x, y, z, w; };
#define __forceinline inline
static void amt_analyze_noise_avx2(uint64_t* result,
    const uchar4x* src0, const uchar4x* src1, const uchar4x* src2,
    int width, int height, int pitch) {
    const __m256i v128b = _mm256_set1_epi8((char)-128);
    // r028: frame-level accumulators - each sad lane grows <= 2040/iter so a 4K
    // frame accumulates ~2.6e8 << 2^63; the 16x per-row extract becomes one pass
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
int main() {
    const int widths[] = {1, 3, 5, 9, 16, 40, 90};
    int bad = 0, cases = 0;
    for (int wi = 0; wi < 7; ++wi) for (int hi = 0; hi < 3; ++hi) {
        int width = widths[wi], height = 5 + hi, pitch = width + 3;
        std::vector<uchar4x> s0((size_t)pitch * (height + 4)), s1((size_t)pitch * (height + 4)), s2((size_t)pitch * (height + 4));
        for (size_t i = 0; i < s0.size(); ++i) { uint8_t a = rand() & 0xFF, b = rand() & 0xFF, c = rand() & 0xFF; s0[i] = {a,a,a,a}; s1[i] = {b,b,b,b}; s2[i] = {c,c,c,c}; }
        uint64_t ref[4] = {0,0,0,0}, got[4] = {0,0,0,0};
        for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
            uint64_t q0 = ((uint64_t*)&s0.data()[2*pitch])[0]; (void)q0;
            int s0v = 0, s1v = 0, sR0 = 0, sR1 = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t b0 = ((uint8_t*)&s0.data()[(size_t)(y+2)*pitch + x])[j];
                uint8_t b1 = ((uint8_t*)&s1.data()[(size_t)(y+2)*pitch + x])[j];
                uint8_t b2 = ((uint8_t*)&s2.data()[(size_t)(y+2)*pitch + x])[j];
                s0v += abs((int)b0 - 128); s1v += abs((int)b1 - 128);
                sR0 += abs((int)b1 - (int)b0); sR1 += abs((int)b2 - (int)b1);
            }
            ref[0] += s0v; ref[1] += s1v; ref[2] += sR0; ref[3] += sR1;
        }
        amt_analyze_noise_avx2(got, s0.data() + 2*pitch, s1.data() + 2*pitch, s2.data() + 2*pitch, width, height, pitch);
        if (ref[0] != got[0] || ref[1] != got[1] || ref[2] != got[2] || ref[3] != got[3]) {
            bad++;
            printf("noise w=%d h=%d: %llu %llu %llu %llu vs %llu %llu %llu %llu\n", width, height,
                (unsigned long long)ref[0], (unsigned long long)ref[1], (unsigned long long)ref[2], (unsigned long long)ref[3],
                (unsigned long long)got[0], (unsigned long long)got[1], (unsigned long long)got[2], (unsigned long long)got[3]);
        }
        cases++;
    }
    printf(bad ? "NOISE IN-TREE FAIL (%d cases)\n" : "NOISE IN-TREE PASS (%d cases)\n", cases);
    return bad ? 1 : 0;
}

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <vector>
struct uchar2x { uint8_t x, y; };
#define __forceinline inline
#if defined(_MSC_VER)
static inline int POPCNT32(unsigned x) { return (int)__popcnt(x); }
#else
static inline int POPCNT32(unsigned x) { return __builtin_popcount(x); }
#endif
static inline int BinomialMerge(int a, int b, int c) { return (a + 2 * b + c + 2) >> 2; }
static void amt_remove_combe2_avx2(uint8_t* dst,
    const uint8_t* src, int width, int height, int pitch,
    const uchar2x* combe, int c_pitch, int thcombe) {
    const __m256i v2 = _mm256_set1_epi16(2);
    for (int y = 0; y < height; ++y) {
        const uint8_t* sr = src + y * pitch;
        uint8_t* dr = dst + y * pitch;
        const uchar2x* crow = combe + (y >> 2) * c_pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            // r023: score reads + mask build via SIMD (p3_mask_from_scores, WSL-verified).
            // 8 scores at even byte offsets -> zero-extend .x -> cmpgt vs th-1 -> packs
            // -> movemask+popcnt for none, unpack-chain 4x replicate for the 32B mask.
            __m128i s16v = _mm_loadu_si128((const __m128i*)(crow + (x >> 2)));
            __m128i xsv = _mm_and_si128(s16v, _mm_set1_epi16(0x00FF));
            __m128i gev = _mm_cmpgt_epi16(xsv, _mm_set1_epi16((short)(thcombe - 1)));
            __m128i m8v = _mm_packs_epi16(gev, gev);
            unsigned none = 8 - POPCNT32((unsigned)_mm_movemask_epi8(m8v) & 0xFF);
            __m256i vb = _mm256_loadu_si256((const __m256i*)(sr + x));
            if (none == 8) {
                _mm256_storeu_si256((__m256i*)(dr + x), vb);
                continue;
            }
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
            // r027: packus(s_lo, s_hi) + permute4x64(0xD8) yields the 32B output order
            // directly (low128 = s0's 16 bytes, high128 = s1's) - replaces the two
            // split packus+permute chains and the vinserti128 merge (5 ops -> 2 ops)
            __m256i pk = _mm256_packus_epi16(s0, s1);
            __m256i merged = _mm256_permute4x64_epi64(pk, 0xD8);
            __m256i out = _mm256_blendv_epi8(vb, merged, maskv);
            _mm256_storeu_si256((__m256i*)(dr + x), out);
        }
        // scalar tail
        for (; x < width; ++x) {
            int score = crow[x >> 2].x;
            if (score >= thcombe) {
                dr[x] = BinomialMerge(sr[x - pitch], sr[x], sr[x + pitch]);
            } else {
                dr[x] = sr[x];
            }
        }
    }
}
int main() {
    const int widths[] = {1, 15, 31, 32, 33, 64, 100};
    int bad = 0, cases = 0;
    srand(777);
    for (int wi = 0; wi < 7; ++wi) for (int th = 0; th < 3; ++th) {
        int width = widths[wi], height = 12, pitch = width + 5;
        int c_pitch = width / 4 + 2;
        std::vector<uint8_t> src((size_t)pitch * (height + 2));
        std::vector<uchar2x> combe2((size_t)c_pitch * (height / 4 + 2));
        for (size_t i = 0; i < src.size(); ++i) src[i] = rand() & 0xFF;
        for (size_t i = 0; i < combe2.size(); ++i) combe2[i] = uchar2x{ (uint8_t)(rand() & 0xFF), (uint8_t)(rand() & 0xFF) };
        int thcombe = th == 0 ? 10 : th == 1 ? 100 : 200;
        std::vector<uint8_t> d1(src.size()), d2(src.size());
        for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
            int score = combe2[(x >> 2) + (y >> 2) * c_pitch].x;
            d1[pitch + x + y * pitch] = (score >= thcombe) ? (uint8_t)BinomialMerge(src[pitch + x + (y - 1) * pitch], src[pitch + x + y * pitch], src[pitch + x + (y + 1) * pitch]) : src[pitch + x + y * pitch];
        }
        amt_remove_combe2_avx2(d2.data() + pitch, src.data() + pitch, width, height, pitch, combe2.data(), c_pitch, thcombe);
        if (memcmp(d1.data(), d2.data(), d1.size())) {
            bad++;
            for (size_t i = 0; i < d1.size(); ++i) if (d1[i] != d2[i]) { printf("rc2 D w=%d th=%d at %zu (x=%zu y=%zu): ref=%d got=%d\n", width, thcombe, i, i % (size_t)pitch, i / (size_t)pitch, d1[i], d2[i]); break; }
        }
        cases++;
    }
    printf(bad ? "RC2 IN-TREE FAIL (%d cases)\n" : "RC2 IN-TREE PASS (%d cases)\n", cases);
    return bad ? 1 : 0;
}

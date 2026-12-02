#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <vector>
struct uchar4x { uint8_t x, y, z, w; };
#define __forceinline inline
static void amt_merge_static_avx2(uchar4x* dstp, const uchar4x* src60, const uchar4x* src30, int pitch,
    const uchar4x* flagp, int width, int height) {
    const uint8_t* f60 = (const uint8_t*)src60;
    const uint8_t* f30 = (const uint8_t*)src30;
    const uint8_t* ffl = (const uint8_t*)flagp;
    uint8_t* fdst = (uint8_t*)dstp;
    const __m256i v128 = _mm256_set1_epi16(128), v64 = _mm256_set1_epi16(64);
    for (int y = 0; y < height; ++y) {
        const uint8_t* r60 = f60 + (size_t)y * pitch * 4;
        const uint8_t* r30 = f30 + (size_t)y * pitch * 4;
        const uint8_t* rfl = ffl + (size_t)y * pitch * 4;
        uint8_t* rd = fdst + (size_t)y * pitch * 4;
        int nb = width * 4;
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
            _mm256_storeu_si256((__m256i*)(rd + b),
                _mm256_permute4x64_epi64(_mm256_packus_epi16(t0, t1), 0xD8));
        }
        for (; b < nb; ++b) {
            int c = rfl[b] > 128 ? 128 : rfl[b], v30 = r30[b], v60 = r60[b];
            rd[b] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
        }
    }
}
static void merge_static_ref(uint8_t* dst, const uint8_t* s60, const uint8_t* s30, const uint8_t* fl,
    int width, int height, int pitch) {
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        int c = fl[x + (size_t)y * pitch], v30 = s30[x + (size_t)y * pitch], v60 = s60[x + (size_t)y * pitch];
        dst[x + (size_t)y * pitch] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
    }
}
int main() {
    const int widths[] = { 1, 3, 5, 9, 16, 33, 64, 100, 360 };
    int bad = 0, cases = 0;
    for (int wi = 0; wi < 9; ++wi) for (int cmax = 0; cmax < 2; ++cmax) {
        int width = widths[wi], height = 7, pitchb = (width * 4 + 7 + 3) & ~3;   // byte pitch, 4-aligned
        std::vector<uint8_t> s60((size_t)pitchb * height), s30((size_t)pitchb * height), fl((size_t)pitchb * height), d1((size_t)pitchb * height), d2((size_t)pitchb * height);
        int ccap = cmax ? 128 : 100;
        for (size_t i = 0; i < s60.size(); ++i) { s60[i] = rand() & 0xFF; s30[i] = rand() & 0xFF; fl[i] = rand() % (ccap + 1); }
        // fork signature: width/pitch in uchar4 units, nb = width*4 bytes
        merge_static_ref(d1.data(), s60.data(), s30.data(), fl.data(), width * 4, height, pitchb);
        amt_merge_static_avx2((uchar4x*)d2.data(), (const uchar4x*)s60.data(), (const uchar4x*)s30.data(), pitchb >> 2, (const uchar4x*)fl.data(), width, height);
        if (memcmp(d1.data(), d2.data(), d1.size())) {
            bad++;
            for (size_t i = 0; i < d1.size(); ++i) if (d1[i] != d2[i]) { printf("merge D w=%d cmax=%d at %zu: ref=%d got=%d\n", width, ccap, i, d1[i], d2[i]); break; }
        }
        cases++;
    }
    printf(bad ? "MERGE IN-TREE FAIL (%d cases)\n" : "MERGE IN-TREE PASS (%d cases)\n", cases);
    return bad ? 1 : 0;
}

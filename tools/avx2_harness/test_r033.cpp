// test_r033: SIMD conversion of convert_uint16_to_uint16_c_avx2 (punch list #1).
// Scalar reference (verbatim from convert_avx2.cpp): dst = src << shiftbits
// (expand, u16 wrap, no clamp - source assumed valid range) or src >> shiftbits.
// SIMD form: 16 u16 / iteration via _mm256_loadu/slli/srli/storeu, 8px __m128i
// tail, scalar rest. Also benches scalar vs SIMD (1080p 10-bit frame).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <initializer_list>
#include <chrono>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#define __forceinline inline
#endif

// ---- scalar reference (verbatim logic) ----
template<bool expandrange, uint8_t shiftbits>
static void convert_ref(const uint8_t* srcp, uint8_t* dstp, int src_rowsize, int src_height, int src_pitch, int dst_pitch) {
    const uint16_t* srcp0 = (const uint16_t*)srcp;
    uint16_t* dstp0 = (uint16_t*)dstp;
    src_pitch /= 2; dst_pitch /= 2;
    const int src_width = src_rowsize / 2;
    for (int y = 0; y < src_height; ++y) {
        for (int x = 0; x < src_width; ++x) {
            if (expandrange) dstp0[x] = (uint16_t)(srcp0[x] << shiftbits);
            else dstp0[x] = (uint16_t)(srcp0[x] >> shiftbits);
        }
        dstp0 += dst_pitch;
        srcp0 += src_pitch;
    }
}

// ---- SIMD form (what the patch will insert) ----
template<bool expandrange, uint8_t shiftbits>
static void convert_simd(const uint8_t* srcp, uint8_t* dstp, int src_rowsize, int src_height, int src_pitch, int dst_pitch) {
    const uint16_t* srcp0 = (const uint16_t*)srcp;
    uint16_t* dstp0 = (uint16_t*)dstp;
    src_pitch /= 2; dst_pitch /= 2;
    const int src_width = src_rowsize / 2;
    for (int y = 0; y < src_height; ++y) {
        int x = 0;
        for (; x + 16 <= src_width; x += 16) {
            __m256i v = _mm256_loadu_si256((const __m256i*)(srcp0 + x));
            __m256i r = expandrange ? _mm256_slli_epi16(v, shiftbits) : _mm256_srli_epi16(v, shiftbits);
            _mm256_storeu_si256((__m256i*)(dstp0 + x), r);
        }
        for (; x + 8 <= src_width; x += 8) {
            __m128i v = _mm_loadu_si128((const __m128i*)(srcp0 + x));
            __m128i r = expandrange ? _mm_slli_epi16(v, shiftbits) : _mm_srli_epi16(v, shiftbits);
            _mm_storeu_si128((__m128i*)(dstp0 + x), r);
        }
        for (; x < src_width; ++x) {
            if (expandrange) dstp0[x] = (uint16_t)(srcp0[x] << shiftbits);
            else dstp0[x] = (uint16_t)(srcp0[x] >> shiftbits);
        }
        dstp0 += dst_pitch;
        srcp0 += src_pitch;
    }
    _mm256_zeroupper();
}

static uint16_t* al16(size_t n) {
    void* p = nullptr;
#if defined(_MSC_VER)
    p = _aligned_malloc(n, 64);
#else
    if (posix_memalign(&p, 64, n)) p = nullptr;
#endif
    if (!p) { fprintf(stderr, "alloc fail\n"); exit(1); }
    return (uint16_t*)p;
}
static void afree(void* q) {
#if defined(_MSC_VER)
    _aligned_free(q);
#else
    free(q);
#endif
}

int main() {
    const int Ws[] = { 1440, 720, 719, 718, 360, 359, 23, 8, 9, 15, 16, 17, 31 };
    const int H = 12;
    int fails = 0, cases = 0;
    // correctness across all 6 template instantiations x width sweep x pitch pads
    for (int er = 0; er <= 1; ++er) {
        for (int sb : { 2, 4, 6 }) {
            for (int w : Ws) {
                for (int pd : { 0, 2 }) {   // element pad
                    const int width = w;              // u16 elements
                    const int pitch = width + pd;      // element stride
                    size_t FR = (size_t)pitch * (H + 2) + 32;
                    uint16_t *s = al16(FR * 2), *d0 = al16(FR * 2), *d1 = al16(FR * 2);
                    for (size_t i = 0; i < FR; ++i) {
                        // 10-bit-ish values (valid range for expand) + full-range values
                        // (bit-exact wrap behavior is what we test - both forms wrap u16)
                        s[i] = (uint16_t)(rand() & 0xFFFF);
                        d0[i] = d1[i] = 0xAB;
                    }
                    if (er) {
                        if (sb == 2) { convert_ref<true, 2>((uint8_t*)s, (uint8_t*)d0, width * 2, H, pitch * 2, pitch * 2); convert_simd<true, 2>((uint8_t*)s, (uint8_t*)d1, width * 2, H, pitch * 2, pitch * 2); }
                        else if (sb == 4) { convert_ref<true, 4>((uint8_t*)s, (uint8_t*)d0, width * 2, H, pitch * 2, pitch * 2); convert_simd<true, 4>((uint8_t*)s, (uint8_t*)d1, width * 2, H, pitch * 2, pitch * 2); }
                        else { convert_ref<true, 6>((uint8_t*)s, (uint8_t*)d0, width * 2, H, pitch * 2, pitch * 2); convert_simd<true, 6>((uint8_t*)s, (uint8_t*)d1, width * 2, H, pitch * 2, pitch * 2); }
                    } else {
                        if (sb == 2) { convert_ref<false, 2>((uint8_t*)s, (uint8_t*)d0, width * 2, H, pitch * 2, pitch * 2); convert_simd<false, 2>((uint8_t*)s, (uint8_t*)d1, width * 2, H, pitch * 2, pitch * 2); }
                        else if (sb == 4) { convert_ref<false, 4>((uint8_t*)s, (uint8_t*)d0, width * 2, H, pitch * 2, pitch * 2); convert_simd<false, 4>((uint8_t*)s, (uint8_t*)d1, width * 2, H, pitch * 2, pitch * 2); }
                        else { convert_ref<false, 6>((uint8_t*)s, (uint8_t*)d0, width * 2, H, pitch * 2, pitch * 2); convert_simd<false, 6>((uint8_t*)s, (uint8_t*)d1, width * 2, H, pitch * 2, pitch * 2); }
                    }
                    for (int y = 0; y < H; ++y)
                        if (memcmp(d0 + (size_t)y * pitch, d1 + (size_t)y * pitch, width * 2)) {
                            printf("FAIL er=%d sb=%d w=%d pd=%d\n", er, sb, w, pd); ++fails; break;
                        }
                    ++cases;
                    afree(s); afree(d0); afree(d1);
                }
            }
        }
    }
    if (fails) { printf("R033 FAIL (%d fails)\n", fails); return 1; }
    printf("R033 ALL PASS (%d cases: SIMD == scalar, all 6 instantiations)\n", cases);

    // ---- bench: 1440x1080 10-bit ----
    const int W = 1440, Hb = 1080, Pb = 1440 + 16;
    uint16_t* s = al16((size_t)Pb * Hb * 2 + 64);
    uint16_t* d = al16((size_t)Pb * Hb * 2 + 64);
    for (size_t i = 0; i < (size_t)Pb * Hb; ++i) s[i] = (uint16_t)(rand() & 0x3FF);
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < 20; ++r) convert_ref<true, 6>((uint8_t*)s, (uint8_t*)d, W * 2, Hb, Pb * 2, Pb * 2);
    auto t1 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < 20; ++r) convert_simd<true, 6>((uint8_t*)s, (uint8_t*)d, W * 2, Hb, Pb * 2, Pb * 2);
    auto t2 = std::chrono::high_resolution_clock::now();
    double ms_ref = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20;
    double ms_simd = std::chrono::duration<double, std::milli>(t2 - t1).count() / 20;
    printf("bench expand<6> 1440x1080: scalar %.3f ms vs SIMD %.3f ms = %.2fx\n", ms_ref, ms_simd, ms_ref / ms_simd);
    afree(s); afree(d);
    return 0;
}

// bench_fn_r034.cpp - AUTO-GENERATED: function-level r033 vs r034 tail A/B
// (r033 = 32px loop + 8px/scalar tail; r034 = right-aligned overlapping
// chunk consuming the tail). Variants extracted verbatim from the fork.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <initializer_list>
#include <chrono>
#if defined(_MSC_VER)
#include <intrin.h>
#define __restrict__ __restrict
#else
#include <x86intrin.h>
#define __forceinline inline
#endif
struct uchar2 { uint8_t x, y; };
struct uchar4 { uint8_t x, y, z, w; };
#ifndef min
#define min(a,b) ((a)<(b)?(a):(b))
#define max(a,b) ((a)>(b)?(a):(b))
#endif
#if defined(_MSC_VER)
#define POPCNT(x) __popcnt(x)
#else
#define POPCNT(x) __builtin_popcount(x)
#endif
bool IsAVX2Available() { return true; }
static inline int BinomialMerge(int a, int b, int c) {
    return (a + 2 * b + c + 2) >> 2;
}
template <bool NT>
static __forceinline void amt_store32(void* p, __m256i v) {
    if (NT) _mm256_stream_si256((__m256i*)p, v); else _mm256_storeu_si256((__m256i*)p, v);
}

template <bool NT> static void amt_compare_frames_avx2_impl(uchar4* dst,
    const uchar4* src0, const uchar4* src1, const uchar4* src2, const uchar4* src3, const uchar4* src4,
    int width, int height, int pitch) {
    // byte-lane u8 min/max: mx >= mn holds per byte, so sub_epi8 (wraps only if
    // the difference would exceed 255, which cannot happen) == sub_epi32 (r023)
    for (int y = 0; y < height; ++y) {
        const uint8_t* r0 = (const uint8_t*)src0 + y * pitch * 4;
        const uint8_t* r1 = (const uint8_t*)src1 + y * pitch * 4;
        const uint8_t* r2 = (const uint8_t*)src2 + y * pitch * 4;
        const uint8_t* r3 = (const uint8_t*)src3 + y * pitch * 4;
        const uint8_t* r4 = (const uint8_t*)src4 + y * pitch * 4;
        uint8_t* q = (uint8_t*)dst + y * pitch * 4;
        int x = 0;
        for (; x + 32 <= width * 4; x += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(r2 + x));
            __m256i d = _mm256_loadu_si256((const __m256i*)(r3 + x));
            __m256i e = _mm256_loadu_si256((const __m256i*)(r4 + x));
            __m256i mn = _mm256_min_epu8(_mm256_min_epu8(a, b), _mm256_min_epu8(c, _mm256_min_epu8(d, e)));
            __m256i mx = _mm256_max_epu8(_mm256_max_epu8(a, b), _mm256_max_epu8(c, _mm256_max_epu8(d, e)));
            amt_store32<NT>(q + x, _mm256_sub_epi8(mx, mn));
        }
        // r034 #6: right-aligned overlapping chunk - position-dependent op,
        // overlapping stores are idempotent, and the chunk consumes the tail
        // (x = nb) so the loops below no-op when it fires. nb - 32 is not
        // guaranteed 32B-aligned, so storeu.
        if ((width * 4 & 31) && width * 4 >= 32) {
            x = width * 4 - 32;
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(r2 + x));
            __m256i d = _mm256_loadu_si256((const __m256i*)(r3 + x));
            __m256i e = _mm256_loadu_si256((const __m256i*)(r4 + x));
            __m256i mn = _mm256_min_epu8(_mm256_min_epu8(a, b), _mm256_min_epu8(c, _mm256_min_epu8(d, e)));
            __m256i mx = _mm256_max_epu8(_mm256_max_epu8(a, b), _mm256_max_epu8(c, _mm256_max_epu8(d, e)));
            _mm256_storeu_si256((__m256i*)(q + x), _mm256_sub_epi8(mx, mn));
            x = width * 4;  // tail consumed
        }
        for (; x + 8 <= width * 4; x += 8) {
            __m128i a = _mm_loadl_epi64((const __m128i*)(r0 + x));
            __m128i b = _mm_loadl_epi64((const __m128i*)(r1 + x));
            __m128i c = _mm_loadl_epi64((const __m128i*)(r2 + x));
            __m128i d = _mm_loadl_epi64((const __m128i*)(r3 + x));
            __m128i e = _mm_loadl_epi64((const __m128i*)(r4 + x));
            __m128i mn = _mm_min_epu8(_mm_min_epu8(a, b), _mm_min_epu8(c, _mm_min_epu8(d, e)));
            __m128i mx = _mm_max_epu8(_mm_max_epu8(a, b), _mm_max_epu8(c, _mm_max_epu8(d, e)));
            _mm_storel_epi64((__m128i*)(q + x), _mm_sub_epi8(mx, mn));
        }
        for (; x < width * 4; ++x) {
            uint8_t mn = (uint8_t)min(min(r0[x], r1[x]), min(r2[x], min(r3[x], r4[x])));
            uint8_t mx = (uint8_t)max(max(r0[x], r1[x]), max(r2[x], max(r3[x], r4[x])));
            q[x] = (uint8_t)(mx - mn);
        }
    }
    if (NT) _mm_sfence();
    _mm256_zeroupper();   // r033: clean upper-YMM before SSE-encoded caller code
}

template <bool NT> static void amt_compare_frames_r033(uchar4* dst,
    const uchar4* src0, const uchar4* src1, const uchar4* src2, const uchar4* src3, const uchar4* src4,
    int width, int height, int pitch) {
    // byte-lane u8 min/max: mx >= mn holds per byte, so sub_epi8 (wraps only if
    // the difference would exceed 255, which cannot happen) == sub_epi32 (r023)
    for (int y = 0; y < height; ++y) {
        const uint8_t* r0 = (const uint8_t*)src0 + y * pitch * 4;
        const uint8_t* r1 = (const uint8_t*)src1 + y * pitch * 4;
        const uint8_t* r2 = (const uint8_t*)src2 + y * pitch * 4;
        const uint8_t* r3 = (const uint8_t*)src3 + y * pitch * 4;
        const uint8_t* r4 = (const uint8_t*)src4 + y * pitch * 4;
        uint8_t* q = (uint8_t*)dst + y * pitch * 4;
        int x = 0;
        for (; x + 32 <= width * 4; x += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(r2 + x));
            __m256i d = _mm256_loadu_si256((const __m256i*)(r3 + x));
            __m256i e = _mm256_loadu_si256((const __m256i*)(r4 + x));
            __m256i mn = _mm256_min_epu8(_mm256_min_epu8(a, b), _mm256_min_epu8(c, _mm256_min_epu8(d, e)));
            __m256i mx = _mm256_max_epu8(_mm256_max_epu8(a, b), _mm256_max_epu8(c, _mm256_max_epu8(d, e)));
            amt_store32<NT>(q + x, _mm256_sub_epi8(mx, mn));
        }
        for (; x + 8 <= width * 4; x += 8) {
            __m128i a = _mm_loadl_epi64((const __m128i*)(r0 + x));
            __m128i b = _mm_loadl_epi64((const __m128i*)(r1 + x));
            __m128i c = _mm_loadl_epi64((const __m128i*)(r2 + x));
            __m128i d = _mm_loadl_epi64((const __m128i*)(r3 + x));
            __m128i e = _mm_loadl_epi64((const __m128i*)(r4 + x));
            __m128i mn = _mm_min_epu8(_mm_min_epu8(a, b), _mm_min_epu8(c, _mm_min_epu8(d, e)));
            __m128i mx = _mm_max_epu8(_mm_max_epu8(a, b), _mm_max_epu8(c, _mm_max_epu8(d, e)));
            _mm_storel_epi64((__m128i*)(q + x), _mm_sub_epi8(mx, mn));
        }
        for (; x < width * 4; ++x) {
            uint8_t mn = (uint8_t)min(min(r0[x], r1[x]), min(r2[x], min(r3[x], r4[x])));
            uint8_t mx = (uint8_t)max(max(r0[x], r1[x]), max(r2[x], max(r3[x], r4[x])));
            q[x] = (uint8_t)(mx - mn);
        }
    }
    if (NT) _mm_sfence();
    _mm256_zeroupper();   // r033: clean upper-YMM before SSE-encoded caller code
}

template <bool NT> static void amt_min_frames_avx2_impl(uchar4* dst,
    const uchar4* src0, const uchar4* src1, const uchar4* src2,
    int width, int height, int pitch) {
    // byte-lane u8 min: all inputs are bytes (0..255), so min_epu8 == min_epi32
    // per element with no widen/pack machinery (r023)
    for (int y = 0; y < height; ++y) {
        const uint8_t* r0 = (const uint8_t*)src0 + y * pitch * 4;
        const uint8_t* r1 = (const uint8_t*)src1 + y * pitch * 4;
        const uint8_t* r2 = (const uint8_t*)src2 + y * pitch * 4;
        uint8_t* q = (uint8_t*)dst + y * pitch * 4;
        int x = 0;
        for (; x + 32 <= width * 4; x += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(r2 + x));
            amt_store32<NT>(q + x, _mm256_min_epu8(a, _mm256_min_epu8(b, c)));
        }
        // r034 #6: right-aligned overlapping chunk (see compare impl note)
        if ((width * 4 & 31) && width * 4 >= 32) {
            x = width * 4 - 32;
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(r2 + x));
            _mm256_storeu_si256((__m256i*)(q + x), _mm256_min_epu8(a, _mm256_min_epu8(b, c)));
            x = width * 4;  // tail consumed
        }
        for (; x + 8 <= width * 4; x += 8) {
            __m128i a = _mm_loadl_epi64((const __m128i*)(r0 + x));
            __m128i b = _mm_loadl_epi64((const __m128i*)(r1 + x));
            __m128i c = _mm_loadl_epi64((const __m128i*)(r2 + x));
            _mm_storel_epi64((__m128i*)(q + x), _mm_min_epu8(a, _mm_min_epu8(b, c)));
        }
        for (; x < width * 4; ++x) {
            q[x] = (uint8_t)min(min(r0[x], r1[x]), r2[x]);
        }
    }
    if (NT) _mm_sfence();
    _mm256_zeroupper();   // r033: clean upper-YMM before SSE-encoded caller code
}

template <bool NT> static void amt_min_frames_r033(uchar4* dst,
    const uchar4* src0, const uchar4* src1, const uchar4* src2,
    int width, int height, int pitch) {
    // byte-lane u8 min: all inputs are bytes (0..255), so min_epu8 == min_epi32
    // per element with no widen/pack machinery (r023)
    for (int y = 0; y < height; ++y) {
        const uint8_t* r0 = (const uint8_t*)src0 + y * pitch * 4;
        const uint8_t* r1 = (const uint8_t*)src1 + y * pitch * 4;
        const uint8_t* r2 = (const uint8_t*)src2 + y * pitch * 4;
        uint8_t* q = (uint8_t*)dst + y * pitch * 4;
        int x = 0;
        for (; x + 32 <= width * 4; x += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(r2 + x));
            amt_store32<NT>(q + x, _mm256_min_epu8(a, _mm256_min_epu8(b, c)));
        }
        for (; x + 8 <= width * 4; x += 8) {
            __m128i a = _mm_loadl_epi64((const __m128i*)(r0 + x));
            __m128i b = _mm_loadl_epi64((const __m128i*)(r1 + x));
            __m128i c = _mm_loadl_epi64((const __m128i*)(r2 + x));
            _mm_storel_epi64((__m128i*)(q + x), _mm_min_epu8(a, _mm_min_epu8(b, c)));
        }
        for (; x < width * 4; ++x) {
            q[x] = (uint8_t)min(min(r0[x], r1[x]), r2[x]);
        }
    }
    if (NT) _mm_sfence();
    _mm256_zeroupper();   // r033: clean upper-YMM before SSE-encoded caller code
}

void amt_remove_combe2_avx2(uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src, int width, int height, int pitch,
    const uchar2* __restrict__ combe, int c_pitch, int thcombe) {
    const __m256i v2 = _mm256_set1_epi16(2);
    for (int y = 0; y < height; ++y) {
        const uint8_t* sr = src + y * pitch;
        uint8_t* dr = dst + y * pitch;
        const uchar2* crow = combe + (y >> 2) * c_pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            // r023: score reads + mask build via SIMD (p3_mask_from_scores, WSL-verified).
            // 8 scores at even byte offsets -> zero-extend .x -> cmpgt vs th-1 -> packs
            // -> movemask+popcnt for none, unpack-chain 4x replicate for the 32B mask.
            __m128i s16v = _mm_loadu_si128((const __m128i*)(crow + (x >> 2)));
            __m128i xsv = _mm_and_si128(s16v, _mm_set1_epi16(0x00FF));
            __m128i gev = _mm_cmpgt_epi16(xsv, _mm_set1_epi16((short)(thcombe - 1)));
            __m128i m8v = _mm_packs_epi16(gev, gev);
            unsigned none = 8 - (unsigned)POPCNT((unsigned)_mm_movemask_epi8(m8v) & 0xFF);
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
        // r034 #6: right-aligned overlapping chunk when width is a multiple
        // of 4 (combe block alignment; the chunk start must be 4-px aligned
        // or the mask blocks map to the wrong pixels). Overlapping stores
        // are idempotent (position-dependent op). width % 4 != 0 keeps the
        // scalar tail below.
        if ((width % 4) == 0 && (width & 31) && width >= 32) {
            x = width - 32;
            __m128i s16v = _mm_loadu_si128((const __m128i*)(crow + (x >> 2)));
            __m128i xsv = _mm_and_si128(s16v, _mm_set1_epi16(0x00FF));
            __m128i gev = _mm_cmpgt_epi16(xsv, _mm_set1_epi16((short)(thcombe - 1)));
            __m128i m8v = _mm_packs_epi16(gev, gev);
            unsigned none = 8 - (unsigned)POPCNT((unsigned)_mm_movemask_epi8(m8v) & 0xFF);
            __m256i vb = _mm256_loadu_si256((const __m256i*)(sr + x));
            if (none == 8) {
                _mm256_storeu_si256((__m256i*)(dr + x), vb);
            } else {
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
                __m256i pk = _mm256_packus_epi16(s0, s1);
                __m256i merged = _mm256_permute4x64_epi64(pk, 0xD8);
                __m256i out = _mm256_blendv_epi8(vb, merged, maskv);
                _mm256_storeu_si256((__m256i*)(dr + x), out);
            }
            x = width;  // tail consumed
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

void amt_remove_combe2_r033(uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src, int width, int height, int pitch,
    const uchar2* __restrict__ combe, int c_pitch, int thcombe) {
    const __m256i v2 = _mm256_set1_epi16(2);
    for (int y = 0; y < height; ++y) {
        const uint8_t* sr = src + y * pitch;
        uint8_t* dr = dst + y * pitch;
        const uchar2* crow = combe + (y >> 2) * c_pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            // r023: score reads + mask build via SIMD (p3_mask_from_scores, WSL-verified).
            // 8 scores at even byte offsets -> zero-extend .x -> cmpgt vs th-1 -> packs
            // -> movemask+popcnt for none, unpack-chain 4x replicate for the 32B mask.
            __m128i s16v = _mm_loadu_si128((const __m128i*)(crow + (x >> 2)));
            __m128i xsv = _mm_and_si128(s16v, _mm_set1_epi16(0x00FF));
            __m128i gev = _mm_cmpgt_epi16(xsv, _mm_set1_epi16((short)(thcombe - 1)));
            __m128i m8v = _mm_packs_epi16(gev, gev);
            unsigned none = 8 - (unsigned)POPCNT((unsigned)_mm_movemask_epi8(m8v) & 0xFF);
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



static uint8_t* al64(size_t n) {
    void* p = nullptr;
#if defined(_MSC_VER)
    p = _aligned_malloc(n, 64);
#else
    if (posix_memalign(&p, 64, n)) p = nullptr;
#endif
    if (!p) { fprintf(stderr, "alloc fail\n"); exit(1); }
    return (uint8_t*)p;
}
static void afree(void* q) {
#if defined(_MSC_VER)
    _aligned_free(q);
#else
    free(q);
#endif
}

// r033 wrapper (template instantiation NT=false) for the renamed fn
static void cmp_r033(uint8_t* d, uint8_t* const* s, int w, int h, int pitch4) {
    amt_compare_frames_r033<false>((uchar4*)d, (const uchar4*)s[0], (const uchar4*)s[1], (const uchar4*)s[2], (const uchar4*)s[3], (const uchar4*)s[4], w, h, pitch4 / 4);
}
static void cmp_r034(uint8_t* d, uint8_t* const* s, int w, int h, int pitch4) {
    amt_compare_frames_avx2_impl<false>((uchar4*)d, (const uchar4*)s[0], (const uchar4*)s[1], (const uchar4*)s[2], (const uchar4*)s[3], (const uchar4*)s[4], w, h, pitch4 / 4);
}
static void mn_r033(uint8_t* d, uint8_t* const* s, int w, int h, int pitch4) {
    amt_min_frames_r033<false>((uchar4*)d, (const uchar4*)s[0], (const uchar4*)s[1], (const uchar4*)s[2], w, h, pitch4 / 4);
}
static void mn_r034(uint8_t* d, uint8_t* const* s, int w, int h, int pitch4) {
    amt_min_frames_avx2_impl<false>((uchar4*)d, (const uchar4*)s[0], (const uchar4*)s[1], (const uchar4*)s[2], w, h, pitch4 / 4);
}

int main() {
    const int Hb = 1080;
    const int ROUNDS = 3, ITERS = 20;
    // ---- compare / min: width in px, nb = w*4. Real KFM rows: 1440 (nb%32=0,
    // tail dormant) and 720 (nb%32=0, dormant). 718 (=2872) fires the tail.
    struct FnBench { const char* name; void (*f033)(uint8_t*, uint8_t* const*, int, int, int); void (*f034)(uint8_t*, uint8_t* const*, int, int, int); };
    FnBench fns[2] = { {"compare", cmp_r033, cmp_r034}, {"min", mn_r033, mn_r034} };
    for (auto& fb : fns) {
        for (int w : { 1440, 720, 718, 716, 360, 180, 90 }) {
            int nb = w * 4;
            int pitch4 = nb + 64;
            size_t FR = (size_t)pitch4 * (Hb + 4);
            uint8_t* bufs[5];
            for (int i = 0; i < 5; ++i) { bufs[i] = al64(FR); for (size_t j = 0; j < FR; ++j) bufs[i][j] = (uint8_t)(rand() & 0xFF); }
            uint8_t* dst = al64(FR);
            double t33 = 0, t34 = 0;
            for (int r = 0; r < ROUNDS; ++r) {
                auto t0 = std::chrono::high_resolution_clock::now();
                for (int k = 0; k < ITERS; ++k) fb.f033(dst, bufs, w, Hb, pitch4);
                auto t1 = std::chrono::high_resolution_clock::now();
                for (int k = 0; k < ITERS; ++k) fb.f034(dst, bufs, w, Hb, pitch4);
                auto t2 = std::chrono::high_resolution_clock::now();
                t33 += std::chrono::duration<double, std::milli>(t1 - t0).count();
                t34 += std::chrono::duration<double, std::milli>(t2 - t1).count();
            }
            printf("%-8s w=%4d (nb=%5d tail=%s): r033 %8.3f ms | r034 %8.3f ms | %5.2fx\n",
                fb.name, w, nb, (nb & 31) ? "FIRES" : "dormant",
                t33 / ROUNDS, t34 / ROUNDS, t33 / t34);
            for (int i = 0; i < 5; ++i) afree(bufs[i]);
            afree(dst);
        }
    }
    // ---- remove_combe2: real planes 1440 (dormant) and 720 (fires, 720%4==0)
    for (double active : { 0.0, 0.5, 1.0 }) {
        for (int w : { 1440, 720, 718, 360, 180 }) {
            int pitch = w + 64;
            size_t FR = (size_t)pitch * (Hb + 4);
            uint8_t* s = al64(FR); uint8_t* d = al64(FR);
            for (size_t i = 0; i < FR; ++i) s[i] = (uint8_t)(rand() & 0xFF);
            int cbw = (w + 3) / 4, cbp = cbw + 2;
            size_t cFR = (size_t)cbp * (Hb / 4 + 2) + 4;
            uchar2* cb = (uchar2*)al64(cFR * 2);
            for (size_t i = 0; i < cFR; ++i) {
                double u = (double)rand() / RAND_MAX;
                cb[i].x = (uint8_t)(u < active ? 255 : 10);
                cb[i].y = 0;
            }
            double t33 = 0, t34 = 0;
            for (int r = 0; r < ROUNDS; ++r) {
                auto t0 = std::chrono::high_resolution_clock::now();
                for (int k = 0; k < ITERS; ++k) amt_remove_combe2_r033(d, s + pitch * 2, w, Hb, pitch, cb, cbp, 100);
                auto t1 = std::chrono::high_resolution_clock::now();
                for (int k = 0; k < ITERS; ++k) amt_remove_combe2_avx2(d, s + pitch * 2, w, Hb, pitch, cb, cbp, 100);
                auto t2 = std::chrono::high_resolution_clock::now();
                t33 += std::chrono::duration<double, std::milli>(t1 - t0).count();
                t34 += std::chrono::duration<double, std::milli>(t2 - t1).count();
            }
            printf("rc2  w=%4d act=%.2f (tail=%s): r033 %8.3f ms | r034 %8.3f ms | %5.2fx\n",
                w, active, ((w & 31) && (w % 4 == 0) && w >= 32) ? "FIRES" : ((w & 31) ? "off(width%4)" : "dormant"),
                t33 / ROUNDS, t34 / ROUNDS, t33 / t34);
            afree(s); afree(d); afree(cb);
        }
    }
    printf("BENCH_FN_R034 DONE\n");
    return 0;
}

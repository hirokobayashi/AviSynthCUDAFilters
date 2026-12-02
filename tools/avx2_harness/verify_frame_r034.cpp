// verify_frame_r034.cpp - AUTO-GENERATED from fork KFM sources (r034)
// Exercises the ACTUAL fork implementations (with the r034 overlapping tails)
// against scalar references, across widths/pads/parities incl. tail widths.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <initializer_list>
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

static __forceinline __m256i amt_widen8bytes(const uint8_t* p) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
}
// compress 8 x i32 (each 0..255 in low byte) -> 8 bytes
// r032: NT (streaming) store helper - bypasses the cache hierarchy, saves the
// RFO on write-dominated output planes. Requires 32B alignment (checked by
// the caller); falls back to a regular store otherwise. _mm_sfence at kernel
// end orders NT stores vs the scalar tails.
template <bool NT> static __forceinline void amt_store32(uint8_t* p, __m256i v) {
    if (NT) _mm256_stream_si256((__m256i*)p, v);
    else _mm256_storeu_si256((__m256i*)p, v);
}

static __forceinline void amt_store8bytes(uint8_t* p, __m256i v) {
    const __m256i sel = _mm256_setr_epi8(0,4,8,12, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1,
                                          0,4,8,12, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1);
    __m256i b = _mm256_shuffle_epi8(v, sel);
    *(int32_t*)(p)     = _mm_cvtsi128_si32(_mm256_castsi256_si128(b));
    *(int32_t*)(p + 4) = _mm_cvtsi128_si32(_mm256_extracti128_si256(b, 1));
}

template <bool NT> static void amt_merge_static_avx2_impl(uchar4* dstp, const uchar4* src60, const uchar4* src30, int pitch,
    const uchar4* flagp, int width, int height) {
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
            amt_store32<NT>(rd + b,
                _mm256_permute4x64_epi64(_mm256_packus_epi16(t0, t1), 0xD8));
        }
        // r034 #6: right-aligned overlapping chunk (see compare impl note).
        // i16 direct form t = c*v30 + (128-c)*v60 + 64, clamped c (r029).
        if ((nb & 31) && nb >= 32) {
            b = nb - 32;
            __m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b)));
            __m256i c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b + 16)));
            __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b)));
            __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b + 16)));
            __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b)));
            __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b + 16)));
            c0 = _mm256_min_epu16(c0, v128);
            c1 = _mm256_min_epu16(c1, v128);
            __m256i t0 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c0, a0),
                            _mm256_mullo_epi16(_mm256_sub_epi16(v128, c0), w0)));
            __m256i t1 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c1, a1),
                            _mm256_mullo_epi16(_mm256_sub_epi16(v128, c1), w1)));
            t0 = _mm256_srli_epi16(t0, 7);
            t1 = _mm256_srli_epi16(t1, 7);
            _mm256_storeu_si256((__m256i*)(rd + b),
                _mm256_permute4x64_epi64(_mm256_packus_epi16(t0, t1), 0xD8));
            b = nb;  // r034 #6: tail consumed
        }
        for (; b < nb; ++b) {
            int c = rfl[b] > 128 ? 128 : rfl[b], v30 = r30[b], v60 = r60[b];
            rd[b] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
        }
    }
    if (NT) _mm_sfence();
    _mm256_zeroupper();   // r033: clean upper-YMM before SSE-encoded caller code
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
    _mm256_zeroupper();   // r033: clean upper-YMM before SSE-encoded caller code
}



// ---------- scalar references ----------
static inline int BinomialMergeRef(int a, int b, int c) {
    return (a + 2 * b + c + 2) >> 2;
}
static void remove_ref(uint8_t* dst, const uint8_t* src, int width, int height, int pitch,
    const uchar2* combe, int c_pitch, int thcombe) {
    for (int y = 0; y < height; ++y) {
        const uchar2* crow = combe + (y >> 2) * c_pitch;
        for (int x = 0; x < width; ++x) {
            int score = crow[x >> 2].x;
            if (score >= thcombe) dst[x + (size_t)y * pitch] = (uint8_t)BinomialMergeRef(src[x + (size_t)(y - 1) * pitch], src[x + (size_t)y * pitch], src[x + (size_t)(y + 1) * pitch]);
            else dst[x + (size_t)y * pitch] = src[x + (size_t)y * pitch];
        }
    }
}
static void compare_ref(uint8_t* dst, const uint8_t* s0, const uint8_t* s1, const uint8_t* s2,
    const uint8_t* s3, const uint8_t* s4, int nb, int height, int pitch) {
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < nb; ++x) {
            uint8_t mn = (uint8_t)min(min(s0[x + (size_t)y * pitch], s1[x + (size_t)y * pitch]), min(s2[x + (size_t)y * pitch], min(s3[x + (size_t)y * pitch], s4[x + (size_t)y * pitch])));
            uint8_t mx = (uint8_t)max(max(s0[x + (size_t)y * pitch], s1[x + (size_t)y * pitch]), max(s2[x + (size_t)y * pitch], max(s3[x + (size_t)y * pitch], s4[x + (size_t)y * pitch])));
            dst[x + (size_t)y * pitch] = (uint8_t)(mx - mn);
        }
}
static void min_ref(uint8_t* dst, const uint8_t* s0, const uint8_t* s1, const uint8_t* s2, int nb, int height, int pitch) {
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < nb; ++x)
            dst[x + (size_t)y * pitch] = (uint8_t)min(min(s0[x + (size_t)y * pitch], s1[x + (size_t)y * pitch]), s2[x + (size_t)y * pitch]);
}
static void merge_ref(uint8_t* dst, const uint8_t* s30, const uint8_t* s60, const uint8_t* fl, int nb, int height, int pitch) {
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < nb; ++x) {
            int c = fl[x + (size_t)y * pitch] > 128 ? 128 : fl[x + (size_t)y * pitch];
            int v30 = s30[x + (size_t)y * pitch], v60 = s60[x + (size_t)y * pitch];
            dst[x + (size_t)y * pitch] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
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

int main() {
    int cases = 0, fails = 0;
    // widths: nb in bytes = w*4 for the uchar4 kernels; plain w for remove
    const int Ws[] = { 360, 359, 358, 180, 179, 178, 90, 89, 88, 8, 9, 10, 15, 16, 17, 23, 31, 32 };
    const int H = 12;
    for (int w : Ws) {
        for (int pd : { 0, 4 }) {
            int nb = w * 4;
            int pitch4 = nb + 32 + pd;   // uchar4-unit pitch = pitch4/4
            int pitch = pitch4 / 4;
            size_t FR = (size_t)pitch4 * (H + 4);
            uint8_t* s0 = al64(FR); uint8_t* s1 = al64(FR); uint8_t* s2 = al64(FR);
            uint8_t* s3 = al64(FR); uint8_t* s4 = al64(FR);
            uint8_t* fl = al64(FR);
            uint8_t* d0 = al64(FR); uint8_t* d1 = al64(FR); uint8_t* d2 = al64(FR);
            for (size_t i = 0; i < FR; ++i) {
                s0[i] = (uint8_t)(rand() & 0xFF); s1[i] = (uint8_t)(rand() & 0xFF);
                s2[i] = (uint8_t)(rand() & 0xFF); s3[i] = (uint8_t)(rand() & 0xFF);
                s4[i] = (uint8_t)(rand() & 0xFF); fl[i] = (uint8_t)(rand() & 0xFF);
            }
            // compare (impl<false> and impl<true> - aligned when pitch%32==0)
            compare_ref(d0, s0, s1, s2, s3, s4, nb, H, pitch4);
            amt_compare_frames_avx2_impl<false>((uchar4*)d1, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, (const uchar4*)s3, (const uchar4*)s4, w, H, pitch);
            int ok = 1;
            for (int y = 0; y < H; ++y) if (memcmp(d0 + (size_t)y*pitch4, d1 + (size_t)y*pitch4, nb)) { ok = 0; break; }
            if (!ok) { printf("FAIL compare w=%d pd=%d\n", w, pd); ++fails; }
            ++cases;
            if ((pitch4 & 31) == 0) {
                memset(d1, 0xAB, FR);
                amt_compare_frames_avx2_impl<true>((uchar4*)d1, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, (const uchar4*)s3, (const uchar4*)s4, w, H, pitch);
                ok = 1;
                for (int y = 0; y < H; ++y) if (memcmp(d0 + (size_t)y*pitch4, d1 + (size_t)y*pitch4, nb)) { ok = 0; break; }
                if (!ok) { printf("FAIL compare-NT w=%d pd=%d\n", w, pd); ++fails; }
                ++cases;
            }
            // min
            min_ref(d0, s0, s1, s2, nb, H, pitch4);
            amt_min_frames_avx2_impl<false>((uchar4*)d1, (const uchar4*)s0, (const uchar4*)s1, (const uchar4*)s2, w, H, pitch);
            ok = 1;
            for (int y = 0; y < H; ++y) if (memcmp(d0 + (size_t)y*pitch4, d1 + (size_t)y*pitch4, nb)) { ok = 0; break; }
            if (!ok) { printf("FAIL min w=%d pd=%d\n", w, pd); ++fails; }
            ++cases;
            // merge
            merge_ref(d0, s3, s4, fl, nb, H, pitch4);
            amt_merge_static_avx2_impl<false>((uchar4*)d1, (const uchar4*)s4, (const uchar4*)s3, pitch, (const uchar4*)fl, w, H);
            ok = 1;
            for (int y = 0; y < H; ++y) if (memcmp(d0 + (size_t)y*pitch4, d1 + (size_t)y*pitch4, nb)) { ok = 0; break; }
            if (!ok) { printf("FAIL merge w=%d pd=%d\n", w, pd); ++fails; }
            ++cases;
            afree(s0); afree(s1); afree(s2); afree(s3); afree(s4); afree(fl);
            afree(d0); afree(d1); afree(d2);
        }
    }
    // remove_combe2 (actual fork function; guard rows around src)
    const int RWs[] = { 1440, 720, 719, 718, 717, 716, 360, 359, 358, 33, 32, 31, 30, 23, 8, 9, 15, 16, 17, 31 };
    for (int w : RWs) {
        for (int pd : { 0, 2 }) {
            int pitch = w + 32 + pd;
            size_t FR = (size_t)pitch * (H + 4);
            uint8_t* s = al64(FR); uint8_t* d0 = al64(FR); uint8_t* d1 = al64(FR);
            for (size_t i = 0; i < FR; ++i) s[i] = (uint8_t)(rand() & 0xFF);
            memset(d0, 0xAB, FR); memset(d1, 0xAB, FR);
            int cbw = (w + 3) / 4, cbp = cbw + 2;
            size_t cFR = (size_t)cbp * (H / 4 + 2) + 4;
            uchar2* cb = (uchar2*)al64(cFR * 2);
            for (size_t i = 0; i < cFR; ++i) { cb[i].x = (uint8_t)(rand() & 0xFF); cb[i].y = (uint8_t)(rand() & 0xFF); }
            const uint8_t* src = s + pitch * 2;
            remove_ref(d0 + pitch * 2, src, w, H, pitch, cb, cbp, 100);
            amt_remove_combe2_avx2(d1 + pitch * 2, src, w, H, pitch, cb, cbp, 100);
            for (int y = 0; y < H; ++y)
                if (memcmp(d0 + pitch*2 + (size_t)y*pitch, d1 + pitch*2 + (size_t)y*pitch, w)) {
                    printf("FAIL remove w=%d pd=%d\n", w, pd); ++fails; break;
                }
            ++cases;
            afree(s); afree(d0); afree(d1); afree(cb);
        }
    }
    if (fails) { printf("FRAME IN-TREE FAIL (%d)\n", fails); return 1; }
    printf("FRAME IN-TREE PASS (%d cases: compare/min/merge NT+storeu, remove_combe2)\n", cases);
    return 0;
}

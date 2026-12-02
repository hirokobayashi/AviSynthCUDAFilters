// AVX2 kernels extracted from MergeStatic.cu
// Built as plain C++ with per-file AVX2 flags (DeblockAVX.cpp pattern).
#include "KFMVectorCompat.h"
#include "MergeStaticAVX2.h"
#include <cstring>

// ---- merge-family AVX2 kernels (uchar4 only) ----
// uchar4 scalar min/max/blend is per-byte (int4 lanes = 4 bytes), so each kernel
// widens u8->i32 (cvtepu8_epi32, 8 bytes -> 8 lanes), operates element-wise, and
// packs back to bytes. merge identity:
//   (c*v30 + (128-c)*v60 + 64)>>7 == ((c*(v30-v60) + (v60<<7)) + 64)>>7

// compress 8 x i32 (each 0..255 in low byte) -> 8 bytes
// NT (streaming) store helper - bypasses the cache hierarchy, saves the
// RFO on write-dominated output planes. Requires 32B alignment (checked by
// the caller); falls back to a regular store otherwise. _mm_sfence at kernel
// end orders NT stores vs the scalar tails.
template <bool NT> static __forceinline void store32(uint8_t* p, __m256i v) {
    if (NT) _mm256_stream_si256((__m256i*)p, v);
    else _mm256_storeu_si256((__m256i*)p, v);
}

// compact 8 i32 lanes (low byte of each) into 8 consecutive u8; "8bytes" = the store width
static __forceinline void store8bytes(uint8_t* p, __m256i v) {
    const __m256i sel = _mm256_setr_epi8(0,4,8,12, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1,
                                          0,4,8,12, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1);
    __m256i b = _mm256_shuffle_epi8(v, sel);
    const int32_t w0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(b));
    const int32_t w1 = _mm_cvtsi128_si32(_mm256_extracti128_si256(b, 1));
    std::memcpy(p, &w0, 4);      // memcpy keeps the u8 buffer access alias-clean
    std::memcpy(p + 4, &w1, 4);
}

// i16 direct form t = c*v30 + (128-c)*v60 + 64. In-pipeline flag producers
// (and_coefs) output c <= 128, where t fits i16 in [64, 32704]. sttclip is
// user-facing (KMergeStatic "ccc"), so c in [0,255] can occur: lanes compute
// t mod 2^16 (mullo/sub/add wrap like the scalar int expression for t in
// [-32321, 65089] when c is clamped to [0,128]), then >>7 with low-byte
// truncate (and(0xFF) + packus) reproduces the scalar tail exactly for the
// clamped domain. Out-of-range c (>128) saturates to 128 (r029) in ALL paths
// here (vector loops and scalar tail); the non-AVX2 CPU scalar cpu_merge_static
// and the GPU kernel wrap via the i32-to-u8 cast instead - intentional
// divergence for out-of-spec c (in-pipeline flags from and_coefs are <=128).
// packus lane order is [t0.lo|t1.lo|t0.hi|t1.hi]; permute4x64(0xD8) restores
// [t0.lo|t0.hi|t1.lo|t1.hi].
template <bool NT> static void merge_static_avx2_impl(uchar4* dstp, const uchar4* src60, const uchar4* src30, int pitch,
    const uchar4* flagp, int width, int height) {
    const uint8_t* f60 = (const uint8_t*)src60;
    const uint8_t* f30 = (const uint8_t*)src30;
    const uint8_t* ffl = (const uint8_t*)flagp;
    uint8_t* fdst = (uint8_t*)dstp;
    const __m256i v128 = _mm256_set1_epi16(128), v64 = _mm256_set1_epi16(64);
    const __m256i vFF = _mm256_set1_epi16(0x00FF);
    const int nb = width * 4;
    // NT main-loop stores may share a 64B line with the storeu/scalar tails;
    // fence between the NT loop and the tails whenever a tail exists.
    const bool nt_tail_hazard = (nb & 31) != 0;
    for (int y = 0; y < height; ++y) {
        const uint8_t* r60 = f60 + (size_t)y * pitch * 4;
        const uint8_t* r30 = f30 + (size_t)y * pitch * 4;
        const uint8_t* rfl = ffl + (size_t)y * pitch * 4;
        uint8_t* rd = fdst + (size_t)y * pitch * 4;
        int b = 0;
        for (; b + 32 <= nb; b += 32) {
            __m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b)));
            __m256i c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b + 16)));
            __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b)));   // = scalar v30
            __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b + 16)));  // = scalar v30
            __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b)));   // = scalar v60
            __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b + 16)));  // = scalar v60
            c0 = _mm256_min_epu16(c0, v128);   // c<=128 guard, same as the scalar tail below
            c1 = _mm256_min_epu16(c1, v128);
            __m256i t0 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c0, a0),
                            _mm256_mullo_epi16(_mm256_sub_epi16(v128, c0), w0)));
            __m256i t1 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c1, a1),
                            _mm256_mullo_epi16(_mm256_sub_epi16(v128, c1), w1)));
            t0 = _mm256_and_si256(_mm256_srli_epi16(t0, 7), vFF);   // (u16 t)>>7 low byte
            t1 = _mm256_and_si256(_mm256_srli_epi16(t1, 7), vFF);   // == scalar, all c in u8
            store32<NT>(rd + b,
                _mm256_permute4x64_epi64(_mm256_packus_epi16(t0, t1), 0xD8));
        }
        if (NT && nt_tail_hazard) _mm_sfence();
        // right-aligned overlapping chunk (see compare impl note).
        // i16 direct form t = c*v30 + (128-c)*v60 + 64, modular lanes.
        if ((nb & 31) && nb >= 32) {
            b = nb - 32;
            __m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b)));
            __m256i c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rfl + b + 16)));
            __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b)));   // = scalar v30
            __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r30 + b + 16)));  // = scalar v30
            __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b)));   // = scalar v60
            __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r60 + b + 16)));  // = scalar v60
            c0 = _mm256_min_epu16(c0, v128);   // c<=128 guard, same as the scalar tail below
            c1 = _mm256_min_epu16(c1, v128);
            __m256i t0 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c0, a0),
                            _mm256_mullo_epi16(_mm256_sub_epi16(v128, c0), w0)));
            __m256i t1 = _mm256_add_epi16(v64, _mm256_add_epi16(_mm256_mullo_epi16(c1, a1),
                            _mm256_mullo_epi16(_mm256_sub_epi16(v128, c1), w1)));
            t0 = _mm256_and_si256(_mm256_srli_epi16(t0, 7), vFF);
            t1 = _mm256_and_si256(_mm256_srli_epi16(t1, 7), vFF);
            _mm256_storeu_si256((__m256i*)(rd + b),
                _mm256_permute4x64_epi64(_mm256_packus_epi16(t0, t1), 0xD8));
            b = nb;  // tail consumed
        }
        for (; b < nb; ++b) {
            int c = rfl[b] > 128 ? 128 : rfl[b], v30 = r30[b], v60 = r60[b];
            rd[b] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
        }
    }
    if (NT) _mm_sfence();
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}

// NT store dispatch - all 32B stores are aligned iff (dst base | pitch*4)
// is 32B-aligned (b is a multiple of 32 within each row).
void cpu_merge_static_avx2(uint8_t* __restrict__ dstp_, const uint8_t* __restrict__ src60_, const uint8_t* __restrict__ src30_, int pitch,
    const uint8_t* __restrict__ flagp_, int width, int height) {
    uchar4* dstp = (uchar4*)dstp_;
    const uchar4* src60 = (const uchar4*)src60_;
    const uchar4* src30 = (const uchar4*)src30_;
    const uchar4* flagp = (const uchar4*)flagp_;
    if ((((uintptr_t)dstp) | ((size_t)pitch * 4u)) & 31u)
        merge_static_avx2_impl<false>(dstp, src60, src30, pitch, flagp, width, height);
    else
        merge_static_avx2_impl<true>(dstp, src60, src30, pitch, flagp, width, height);
}

template <bool NT> static void compare_frames_avx2_impl(uchar4* dst,
    const uchar4* src0, const uchar4* src1, const uchar4* src2, const uchar4* src3, const uchar4* src4,
    int width, int height, int pitch) {
    // byte-lane u8 min/max: mx >= mn holds per byte, so sub_epi8 (wraps only if
    // the difference would exceed 255, which cannot happen) == sub_epi32
    // NT main-loop stores may share a 64B line with the storeu/scalar tails;
    // fence between the NT loop and the tails whenever a tail exists.
    const bool nt_tail_hazard = (width * 4 & 31) != 0;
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
            store32<NT>(q + x, _mm256_sub_epi8(mx, mn));
        }
        if (NT && nt_tail_hazard) _mm_sfence();
        // right-aligned overlapping chunk - position-dependent op,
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
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}

// NT store dispatch (see cpu_merge_static_avx2)
void cpu_compare_frames_avx2(uint8_t* __restrict__ dst_,
    const uint8_t* __restrict__ src0_, const uint8_t* __restrict__ src1_, const uint8_t* __restrict__ src2_, const uint8_t* __restrict__ src3_, const uint8_t* __restrict__ src4_,
    int width, int height, int pitch) {
    uchar4* dst = (uchar4*)dst_;
    const uchar4* src0 = (const uchar4*)src0_;
    const uchar4* src1 = (const uchar4*)src1_;
    const uchar4* src2 = (const uchar4*)src2_;
    const uchar4* src3 = (const uchar4*)src3_;
    const uchar4* src4 = (const uchar4*)src4_;
    if ((((uintptr_t)dst) | ((size_t)pitch * 4u)) & 31u)
        compare_frames_avx2_impl<false>(dst, src0, src1, src2, src3, src4, width, height, pitch);
    else
        compare_frames_avx2_impl<true>(dst, src0, src1, src2, src3, src4, width, height, pitch);
}

template <bool NT> static void min_frames_avx2_impl(uchar4* dst,
    const uchar4* src0, const uchar4* src1, const uchar4* src2,
    int width, int height, int pitch) {
    // byte-lane u8 min: all inputs are bytes (0..255), so min_epu8 == min_epi32
    // per element with no widen/pack machinery
    // NT main-loop stores may share a 64B line with the storeu/scalar tails;
    // fence between the NT loop and the tails whenever a tail exists.
    const bool nt_tail_hazard = (width * 4 & 31) != 0;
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
            store32<NT>(q + x, _mm256_min_epu8(a, _mm256_min_epu8(b, c)));
        }
        if (NT && nt_tail_hazard) _mm_sfence();
        // right-aligned overlapping chunk (see compare impl note)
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
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}

// NT store dispatch (see cpu_merge_static_avx2)
void cpu_min_frames_avx2(uint8_t* __restrict__ dst_,
    const uint8_t* __restrict__ src0_, const uint8_t* __restrict__ src1_, const uint8_t* __restrict__ src2_,
    int width, int height, int pitch) {
    uchar4* dst = (uchar4*)dst_;
    const uchar4* src0 = (const uchar4*)src0_;
    const uchar4* src1 = (const uchar4*)src1_;
    const uchar4* src2 = (const uchar4*)src2_;
    if ((((uintptr_t)dst) | ((size_t)pitch * 4u)) & 31u)
        min_frames_avx2_impl<false>(dst, src0, src1, src2, width, height, pitch);
    else
        min_frames_avx2_impl<true>(dst, src0, src1, src2, width, height, pitch);
}
// ---- AVX2 cpu_and_coefs (uchar4 only) ----
// per-byte float4 math (mul/add separate, no FMA), 16 groups/iter = 8 x 8-byte sub-chunks.
// combe = clamp(c*invcombe - 1, -0.5, 0.5), diff = clamp(s*(-invdiff) + 1, -0.5, 0.5),
// tmp = max(combe+diff, 0)*128 + 0.5; C-cast float->uchar == cvttps2dq + byte trunc.
// NaN divergence (accepted, documented r034 review #2): the scalar clamp is a
// ternary chain (v<lo?lo:(v>hi?hi:v)) so NaN passes through and the scalar
// max(NaN,0) ternary then yields 0; min_ps/max_ps return the second operand on
// NaN, so the SIMD clamp maps NaN to 0.5 and it flows on as a normal value
// (e.g. c=0 with invcombe=inf: scalar output 0, SIMD 128). Reachable only via
// degenerate user thresholds (KAnalyzeStatic thcombe/thdiff = 0 or < ~1e-38
// makes 1/x overflow to +inf; NaN then needs 0*inf, i.e. a c=0 or s=0 pixel).
// Any finite nonzero threshold never produces NaN/inf and both paths are
// bit-identical. GPU (kl_and_coefs) agrees with the CPU scalar here.
void cpu_and_coefs_avx2(uint8_t* __restrict__ dstp_, const uint8_t* __restrict__ diffp_,
    int width, int height, int pitch, float invcombe, float invdiff) {
    uchar4* dstp = (uchar4*)dstp_;
    const uchar4* diffp = (const uchar4*)diffp_;
    const __m256 vm05 = _mm256_set1_ps(-0.5f);
    const __m256 vp05 = _mm256_set1_ps(0.5f);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vm1 = _mm256_set1_ps(-1.0f);
    const __m256 v128 = _mm256_set1_ps(128.0f);
    const __m256 v05h = _mm256_set1_ps(0.5f);
    const __m256 vinc = _mm256_set1_ps(invcombe);
    const __m256 vninv = _mm256_set1_ps(-invdiff);
    const __m256 vzero = _mm256_setzero_ps();
    for (int y = 0; y < height; ++y) {
        uint8_t* rd = (uint8_t*)(dstp + y * pitch);
        const uint8_t* rs = (const uint8_t*)(diffp + y * pitch);
        int nb = width * 4;
        int b = 0;
        for (; b + 64 <= nb; b += 64) {
            for (int k = 0; k < 8; ++k) {
                __m256i di = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rd + b + 8 * k)));
                __m256i si = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rs + b + 8 * k)));
                __m256 df = _mm256_cvtepi32_ps(di);
                __m256 sf = _mm256_cvtepi32_ps(si);
                __m256 combe = _mm256_mul_ps(df, vinc);
                combe = _mm256_add_ps(combe, vm1);
                combe = _mm256_max_ps(_mm256_min_ps(combe, vp05), vm05);
                __m256 dif = _mm256_mul_ps(sf, vninv);
                dif = _mm256_add_ps(dif, vone);
                dif = _mm256_max_ps(_mm256_min_ps(dif, vp05), vm05);
                __m256 t = _mm256_add_ps(combe, dif);
                t = _mm256_max_ps(t, vzero);
                t = _mm256_mul_ps(t, v128);
                t = _mm256_add_ps(t, v05h);
                __m256i ti = _mm256_cvttps_epi32(t);
                store8bytes(rd + b + 8 * k, ti);
            }
        }
        int xg = b >> 2;
        for (; xg < width; ++xg) {
            float4 combe = clamp(to_float(dstp[xg + y * pitch]) * invcombe + (-1.0f), -0.5f, 0.5f);
            float4 dif = clamp(to_float(diffp[xg + y * pitch]) * (-invdiff) + 1.0f, -0.5f, 0.5f);
            float4 tf = max(combe + dif, 0.0f) * 128.0f + 0.5f;
            dstp[xg + y * pitch] = VHelper<uchar4>::cast_to(tf);
        }
    }
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}



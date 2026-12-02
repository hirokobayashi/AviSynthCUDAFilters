// AVX2 kernels extracted from DecombeUCF.cu
// Built as plain C++ with per-file AVX2 flags (DeblockAVX.cpp pattern).
#include "KFMVectorCompat.h"
#include "DecombeUCFAVX2.h"
#include <cstring>

// ---- AVX2 cpu_noise_clip (uchar4 only) ----
// s = (to_int(src) - to_int(noise) + 256) >> 1 fits i16 (range [0,255]); limitter in i16.
// limitter: x==128 -> 128; x<128: ((127-range)<x)&(x<128-nmin) ? 0 : 56;
//           x>128: ((128+nmin)<x)&(x<(129+range)) ? 255 : 199
static inline __m256i limitter16(__m256i x, __m256i nmin16, __m256i range16) {
    const __m256i v128  = _mm256_set1_epi16(128);
    const __m256i v127  = _mm256_set1_epi16(127);
    const __m256i v129  = _mm256_set1_epi16(129);
    const __m256i v56   = _mm256_set1_epi16(56);
    const __m256i v199  = _mm256_set1_epi16(199);
    const __m256i v255  = _mm256_set1_epi16(255);
    const __m256i v0    = _mm256_setzero_si256();

    __m256i lo_bound = _mm256_sub_epi16(v127, range16);
    __m256i hi_bound = _mm256_sub_epi16(v128, nmin16);
    __m256i cond_lo  = _mm256_and_si256(
        _mm256_cmpgt_epi16(x, lo_bound), _mm256_cmpgt_epi16(hi_bound, x));
    __m256i below    = _mm256_blendv_epi8(v56, v0, cond_lo);

    __m256i lo_bound2 = _mm256_add_epi16(v128, nmin16);
    __m256i hi_bound2 = _mm256_add_epi16(v129, range16);
    __m256i cond_hi   = _mm256_and_si256(
        _mm256_cmpgt_epi16(x, lo_bound2), _mm256_cmpgt_epi16(hi_bound2, x));
    __m256i above     = _mm256_blendv_epi8(v199, v255, cond_hi);

    __m256i is_below = _mm256_cmpgt_epi16(v128, x);
    __m256i res      = _mm256_blendv_epi8(above, below, is_below);
    res = _mm256_blendv_epi8(res, v128, _mm256_cmpeq_epi16(x, v128));
        return res;
}

// 16 uchar4 (64 bytes) per iteration, u16-widen path.
void cpu_noise_clip_avx2(uint8_t* __restrict__ dst_, const uint8_t* __restrict__ src_, const uint8_t* __restrict__ noise_,
    int width, int height, int pitch, int nmin, int range) {
    uchar4* dst = (uchar4*)dst_;
    const uchar4* src = (const uchar4*)src_;
    const uchar4* noise = (const uchar4*)noise_;
    // limitter input x is u8-domain [0,255]; its decisions depend on nmin/range only
    // through the bounds 128+-nmin and 127/129+-range. The exact saturation windows
    // are nmin in [-127,128], range in [0,128]: below-branch (127-range)<x saturates
    // outside range[0,128]; x<(128-nmin) becomes identically false for nmin>=128
    // (128-nmin<=0, x>=0) - note nmin=127 vs 128 differ at x=0, so 128 is the exact
    // upper clamp (an upper clamp of 127 would wrongly enable `0 < 128-127` at x=0).
    // Keeps the i16 bounds and the (short) casts exact for arbitrary user ints,
    // matching the scalar tail over the whole domain.
    nmin = nmin < -127 ? -127 : (nmin > 128 ? 128 : nmin);
    range = range < 0 ? 0 : (range > 128 ? 128 : range);
    const __m256i v256 = _mm256_set1_epi16(256);
    const __m256i vnmin = _mm256_set1_epi16((short)nmin);
    const __m256i vrange = _mm256_set1_epi16((short)range);
    for (int y = 0; y < height; ++y) {
        const uchar4* sr = src + y * pitch;
        const uchar4* nr = noise + y * pitch;
        uchar4* dr = dst + y * pitch;
        int x = 0;
        for (; x + 16 <= width; x += 16) {
            __m256i vs[2] = { _mm256_loadu_si256((const __m256i*)(sr + x)),
                              _mm256_loadu_si256((const __m256i*)(sr + x + 8)) };
            __m256i vn[2] = { _mm256_loadu_si256((const __m256i*)(nr + x)),
                              _mm256_loadu_si256((const __m256i*)(nr + x + 8)) };
            __m256i out[2];
            for (int c = 0; c < 2; ++c) {
                __m128i slo = _mm256_castsi256_si128(vs[c]);
                __m128i shi = _mm256_extracti128_si256(vs[c], 1);
                __m128i nlo = _mm256_castsi256_si128(vn[c]);
                __m128i nhi = _mm256_extracti128_si256(vn[c], 1);
                // 16 bytes (4 px) -> 16 u16 lanes
                __m256i ws = _mm256_add_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(slo), _mm256_cvtepu8_epi16(nlo)), v256);
                __m256i wl = _mm256_srai_epi16(ws, 1);
                __m256i lim_lo = limitter16(wl, vnmin, vrange);
                __m256i ws2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(shi), _mm256_cvtepu8_epi16(nhi)), v256);
                __m256i wl2 = _mm256_srai_epi16(ws2, 1);
                __m256i lim_hi = limitter16(wl2, vnmin, vrange);
                // packus(lim_lo, lim_hi) + permute4x64(0xD8) packs both halves at once
                // (low 128 = lim_lo bytes, high 128 = lim_hi bytes) - 2 ops instead of 4
                __m256i pk = _mm256_packus_epi16(lim_lo, lim_hi);
                __m256i pp = _mm256_permute4x64_epi64(pk, 0xD8);
                __m128i flo = _mm256_castsi256_si128(pp);
                __m128i fhi = _mm256_extracti128_si256(pp, 1);
                out[c] = _mm256_set_m128i(fhi, flo);  // 32 bytes = 8 px of this chunk
            }
            _mm256_storeu_si256((__m256i*)(dr + x), out[0]);
            _mm256_storeu_si256((__m256i*)(dr + x + 8), out[1]);
        }
        for (; x < width; ++x) {
            auto s = (to_int(sr[x]) - to_int(nr[x]) + 256) >> 1;
            int4 tmp = {
              dev_limitter(s.x, nmin, range),
              dev_limitter(s.y, nmin, range),
              dev_limitter(s.z, nmin, range),
              dev_limitter(s.w, nmin, range)
            };
            dst[x + y * pitch] = VHelper<uchar4>::cast_to(tmp);
        }
    }
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}

void cpu_analyze_noise_avx2(uint64_t* __restrict__ result,
    const uint8_t* __restrict__ src0_, const uint8_t* __restrict__ src1_, const uint8_t* __restrict__ src2_,
    int width, int height, int pitch) {
    const uchar4* src0 = (const uchar4*)src0_;
    const uchar4* src1 = (const uchar4*)src1_;
    const uchar4* src2 = (const uchar4*)src2_;
    const __m256i v128b = _mm256_set1_epi8((char)-128);
    // frame-level accumulators - each sad lane grows <= 2040/iter so a 4K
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
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}

// ---- AVX2 cpu_analyze_diff (uchar4 only) ----
// 2 uchar4 groups (8px) per 8B load widened to 8xint32
// lanes; CalcCombe in 8 int32 lanes; horizontal sum via extract+add.

static __forceinline __m256i to_int_x8(const uchar4* two) {   // 2 groups = 8px
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)two));
}
static __forceinline __m256i combe_5row(__m256i va, __m256i vb, __m256i vc, __m256i vd, __m256i ve) {
    __m256i t  = _mm256_add_epi32(va, _mm256_slli_epi32(vc, 2));
    t = _mm256_add_epi32(t, ve);
    __m256i bd = _mm256_add_epi32(vb, vd);
    t = _mm256_sub_epi32(t, _mm256_slli_epi32(bd, 1));
    t = _mm256_sub_epi32(t, bd);
    __m256i m  = _mm256_srai_epi32(t, 31);
    return _mm256_sub_epi32(_mm256_xor_si256(t, m), m);
}
static __forceinline long long sum_i32_lanes(__m256i v) {
    __m128i s  = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    __m128i sh = _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2));
    __m128i p  = _mm_add_epi32(s, sh);
    __m128i q  = _mm_shuffle_epi32(p, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(p, q));
}
static __forceinline __m128i to_int_x4(uchar4 a) {
    return _mm_cvtepu8_epi32(_mm_cvtsi32_si128(*(const int*)&a));
}
static __forceinline __m128i combe_5row(__m128i va, __m128i vb, __m128i vc, __m128i vd, __m128i ve) {
    __m128i t  = _mm_add_epi32(va, _mm_slli_epi32(vc, 2));
    t = _mm_add_epi32(t, ve);
    __m128i bd = _mm_add_epi32(vb, vd);
    t = _mm_sub_epi32(t, _mm_slli_epi32(bd, 1));
    t = _mm_sub_epi32(t, bd);
    __m128i m  = _mm_srai_epi32(t, 31);
    return _mm_sub_epi32(_mm_xor_si128(t, m), m);
}
static __forceinline int sum_i32_lanes(__m128i v) {
    __m128i sh = _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2));
    __m128i p  = _mm_add_epi32(v, sh);
    __m128i q  = _mm_shuffle_epi32(p, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(p, q));
}

// AVX2 version of cpu_analyze_diff (uchar4 only)
void cpu_analyze_diff_avx2(
    uint64_t* __restrict__ result, const uint8_t* __restrict__ f0_, const uint8_t* __restrict__ f1_,
    int width, int height, int pitch) {
    const uchar4* f0 = (const uchar4*)f0_;
    const uchar4* f1 = (const uchar4*)f1_;
    uint64_t sum0 = 0, sum1 = 0;
    for (int y = 0; y < height; ++y) {
        // sum0: 5 rows of f0 as-is (y-2 .. y+2)
        const uchar4* p0 = f0 + (size_t)(y - 2) * pitch;
        const uchar4* p1 = f0 + (size_t)(y - 1) * pitch;
        const uchar4* p2 = f0 + (size_t)(y + 0) * pitch;
        const uchar4* p3 = f0 + (size_t)(y + 1) * pitch;
        const uchar4* p4 = f0 + (size_t)(y + 2) * pitch;
        // sum1: parity-interleaved (y odd: f0,f1,f0,f1,f0 / y even: f1,f0,f1,f0,f1)
        const uchar4* q0 = ((y & 1) ? p0 : f1 + (size_t)(y - 2) * pitch);
        const uchar4* q1 = ((y & 1) ? f1 + (size_t)(y - 1) * pitch : p1);
        const uchar4* q2 = ((y & 1) ? p2 : f1 + (size_t)(y + 0) * pitch);
        const uchar4* q3 = ((y & 1) ? f1 + (size_t)(y + 1) * pitch : p3);
        const uchar4* q4 = ((y & 1) ? p4 : f1 + (size_t)(y + 2) * pitch);
        // dedup-widen between the p-set and q-set (10 -> 7-8 widens/iter).
        // y odd : q = (p0, f1[y-1], p2, f1[y+1], p4) -> 5 p-widens + 2 f1-widens
        // y even: q = (f1[y-2], p1, f1[y], p3, f1[y+2]) -> 5 p-widens + 3 f1-widens
        // i16 combe (|max| 1530), abs via vpabsw, madd flush to i32 every 20 iters
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        __m256i a16_0 = _mm256_setzero_si256(), a16_1 = _mm256_setzero_si256();
        int flush = 0;
        int x = 0;
        if (y & 1) {
            const uchar4* f1b = f1 + (size_t)(y - 1) * pitch;
            const uchar4* f1d = f1 + (size_t)(y + 1) * pitch;
            for (; x + 4 <= width; x += 4) {   // 4 groups (16px) at a time
                __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p0 + x)));
                __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p1 + x)));
                __m256i w2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p2 + x)));
                __m256i w3 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p3 + x)));
                __m256i w4 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p4 + x)));
                __m256i qb = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(f1b + x)));
                __m256i qd = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(f1d + x)));
                __m256i bd = _mm256_add_epi16(w1, w3);
                __m256i bdq = _mm256_add_epi16(qb, qd);
                // y odd: q = (p0, f1[y-1], p2, f1[y+1], p4) -> A/C/E terms shared with sum0
                __m256i ace = _mm256_add_epi16(_mm256_add_epi16(w0, _mm256_slli_epi16(w2, 2)), w4);
                __m256i t = _mm256_sub_epi16(ace, _mm256_add_epi16(bd, _mm256_slli_epi16(bd, 1)));
                __m256i t2 = _mm256_sub_epi16(ace, _mm256_add_epi16(bdq, _mm256_slli_epi16(bdq, 1)));
                a16_0 = _mm256_add_epi16(a16_0, _mm256_abs_epi16(t));
                a16_1 = _mm256_add_epi16(a16_1, _mm256_abs_epi16(t2));
                if (++flush == 20) {
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
                    a16_0 = _mm256_setzero_si256(); a16_1 = _mm256_setzero_si256();
                    flush = 0;
                }
            }
        } else {
            const uchar4* f1a = f1 + (size_t)(y - 2) * pitch;
            const uchar4* f1c = f1 + (size_t)(y + 0) * pitch;
            const uchar4* f1e = f1 + (size_t)(y + 2) * pitch;
            for (; x + 4 <= width; x += 4) {   // 4 groups (16px) at a time
                __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p0 + x)));
                __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p1 + x)));
                __m256i w2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p2 + x)));
                __m256i w3 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p3 + x)));
                __m256i w4 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p4 + x)));
                __m256i qa = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(f1a + x)));
                __m256i qc = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(f1c + x)));
                __m256i qe = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(f1e + x)));
                __m256i bd = _mm256_add_epi16(w1, w3);
                __m256i t = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(w0, _mm256_slli_epi16(w2, 2)), w4),
                    _mm256_add_epi16(bd, _mm256_slli_epi16(bd, 1)));
                // y even: q = (f1a, p1, f1c, p3, f1e) -> B/D terms are w1/w3 (same as sum0's bd)
                __m256i t2 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(qa, _mm256_slli_epi16(qc, 2)), qe),
                    _mm256_add_epi16(bd, _mm256_slli_epi16(bd, 1)));
                a16_0 = _mm256_add_epi16(a16_0, _mm256_abs_epi16(t));
                a16_1 = _mm256_add_epi16(a16_1, _mm256_abs_epi16(t2));
                if (++flush == 20) {
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
                    a16_0 = _mm256_setzero_si256(); a16_1 = _mm256_setzero_si256();
                    flush = 0;
                }
            }
        }
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
        for (; x + 2 <= width; x += 2) {   // i32 tail: 2 groups when width%4 >= 2
            acc0 = _mm256_add_epi32(acc0, combe_5row(to_int_x8(p0 + x), to_int_x8(p1 + x),
                to_int_x8(p2 + x), to_int_x8(p3 + x), to_int_x8(p4 + x)));
            acc1 = _mm256_add_epi32(acc1, combe_5row(to_int_x8(q0 + x), to_int_x8(q1 + x),
                to_int_x8(q2 + x), to_int_x8(q3 + x), to_int_x8(q4 + x)));
        }
        sum0 += (uint64_t)sum_i32_lanes(acc0);
        sum1 += (uint64_t)sum_i32_lanes(acc1);
        if (x < width) {   // last group when width is odd
            sum0 += sum_i32_lanes(combe_5row(to_int_x4(p0[x]), to_int_x4(p1[x]),
                to_int_x4(p2[x]), to_int_x4(p3[x]), to_int_x4(p4[x])));
            sum1 += sum_i32_lanes(combe_5row(to_int_x4(q0[x]), to_int_x4(q1[x]),
                to_int_x4(q2[x]), to_int_x4(q3[x]), to_int_x4(q4[x])));
        }
    }
    result[0] += sum0;
    result[1] += sum1;
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}



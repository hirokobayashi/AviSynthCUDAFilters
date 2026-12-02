// AVX2 kernels extracted from CombingAnalyze.cu
// Built as plain C++ with per-file AVX2 flags (DeblockAVX.cpp pattern).
#include "KFMVectorCompat.h"
#include "CombingAnalyzeAVX2.h"
#include <cstring>

// ---- AVX2 cpu_analyze_frame (u8 only, SAD-based block sums - 4 qword lanes = 4 blocks/iter) ----
// Vector form of the scalar calc_combe (CombingAnalyze.cu): 8 rows x 32 px at
// once, one lane group per 8-px block. combe = pos - neg; pos = sad(adjacent)
// + sad(ends), neg = sad(even/odd gaps).
// Each 32-byte iter covers blocks bx..bx+6 (8 px each); sad lanes map 1:1 onto blocks.
// |combe| <= 6*8*255 = 12240 fits int32; pos-neg wraps in u64, low 32 bits read as int.

static __forceinline __m256i combe32_sad(__m256i L0, __m256i L1, __m256i L2, __m256i L3,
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
// Vector form of the scalar calc_diff (CombingAnalyze.cu): 4 row-pair abs
// diffs -> 4 qword lanes (same 8-px block layout)
static __forceinline __m256i diff32_sad(__m256i a0, __m256i b0, __m256i a1, __m256i b1,
                                            __m256i a2, __m256i b2, __m256i a3, __m256i b3) {
    __m256i t = _mm256_add_epi64(_mm256_sad_epu8(a0, b0), _mm256_sad_epu8(a1, b1));
    t = _mm256_add_epi64(t, _mm256_sad_epu8(a2, b2));
    t = _mm256_add_epi64(t, _mm256_sad_epu8(a3, b3));
    return t;
}
// constant-index qword extract (variable index is not a compile-time constant for MSVC)
// pack-based SIMD store epilogue for one 8-block band. Replaces
// 8x lane32 + 8x store_block (32 extracts + 32 scattered scalar
// stores) with vpermd compaction -> variable srai -> dword interleaves ->
// packs/packus -> 2x16B linear storeu (~36 vector uops total).
// clamp255(v>>shift) is exact through the packs(signed)-then-packus(unsigned)
// saturation pair: v<0 -> negative i16 -> 0u8; v>255 -> 255u8.
template<bool PARITY>
static __forceinline void store_band8(uchar2* flag, int fpitch, int bx, int by, int shift,
    __m256i cP, __m256i cM, __m256i dT, __m256i dB,
    __m256i cPs, __m256i cMs, __m256i dTs, __m256i dBs) {
    // compact the 4 active dwords (per-qword low dword, blocks bx,bx+2,bx+4,bx+6) to lo128
    const __m256i idx = _mm256_setr_epi32(0, 2, 4, 6, 7, 7, 7, 7);
    const __m256i vs = _mm256_set1_epi32(shift);   // runtime shift amount (loop-invariant)
    __m256i vp = _mm256_srav_epi32(_mm256_permutevar8x32_epi32(cP, idx), vs);
    __m256i vm = _mm256_srav_epi32(_mm256_permutevar8x32_epi32(cM, idx), vs);
    __m256i vt = _mm256_srav_epi32(_mm256_permutevar8x32_epi32(dT, idx), vs);
    __m256i vb = _mm256_srav_epi32(_mm256_permutevar8x32_epi32(dB, idx), vs);
    __m256i vps = _mm256_srav_epi32(_mm256_permutevar8x32_epi32(cPs, idx), vs);
    __m256i vms = _mm256_srav_epi32(_mm256_permutevar8x32_epi32(cMs, idx), vs);
    __m256i vts = _mm256_srav_epi32(_mm256_permutevar8x32_epi32(dTs, idx), vs);
    __m256i vbs = _mm256_srav_epi32(_mm256_permutevar8x32_epi32(dBs, idx), vs);
    // even/odd dword interleave -> block order (lo = b0..b3, hi = b4..b7)
    __m128i s0e = _mm256_castsi256_si128(PARITY ? vp : vm), s0o = _mm256_castsi256_si128(PARITY ? vps : vms);
    __m128i s2e = _mm256_castsi256_si128(PARITY ? vm : vp), s2o = _mm256_castsi256_si128(PARITY ? vms : vps);
    __m128i s1e = _mm256_castsi256_si128(vt), s1o = _mm256_castsi256_si128(vts);
    __m128i s3e = _mm256_castsi256_si128(vb), s3o = _mm256_castsi256_si128(vbs);
    __m128i s0lo = _mm_unpacklo_epi32(s0e, s0o), s0hi = _mm_unpackhi_epi32(s0e, s0o);
    __m128i s1lo = _mm_unpacklo_epi32(s1e, s1o), s1hi = _mm_unpackhi_epi32(s1e, s1o);
    __m128i s2lo = _mm_unpacklo_epi32(s2e, s2o), s2hi = _mm_unpackhi_epi32(s2e, s2o);
    __m128i s3lo = _mm_unpacklo_epi32(s3e, s3o), s3hi = _mm_unpackhi_epi32(s3e, s3o);
    // (s0,s1) pair interleave per row: unpacklo = b0,b1, unpackhi = b2,b3
    __m128i r0a = _mm_unpacklo_epi32(s0lo, s1lo), r0b = _mm_unpackhi_epi32(s0lo, s1lo);
    __m128i r0c = _mm_unpacklo_epi32(s0hi, s1hi), r0d = _mm_unpackhi_epi32(s0hi, s1hi);
    __m128i r1a = _mm_unpacklo_epi32(s2lo, s3lo), r1b = _mm_unpackhi_epi32(s2lo, s3lo);
    __m128i r1c = _mm_unpacklo_epi32(s2hi, s3hi), r1d = _mm_unpackhi_epi32(s2hi, s3hi);
    // i32 -> i16 (signed sat, negatives survive) -> u8 (unsigned sat = clamp255)
    __m128i row0 = _mm_packus_epi16(_mm_packs_epi32(r0a, r0b), _mm_packs_epi32(r0c, r0d));
    __m128i row1 = _mm_packus_epi16(_mm_packs_epi32(r1a, r1b), _mm_packs_epi32(r1c, r1d));
    uint8_t* p0 = (uint8_t*)flag + (size_t)(2 * (by + 1) + 0) * fpitch * 2 + (bx + 1) * 2;
    uint8_t* p1 = (uint8_t*)flag + (size_t)(2 * (by + 1) + 1) * fpitch * 2 + (bx + 1) * 2;
    _mm_storeu_si128((__m128i*)p0, row0);
    _mm_storeu_si128((__m128i*)p1, row1);
}
static __forceinline uint8_t clamp255(int v) { return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v)); }
static __forceinline void store_block(uchar2* flag, int fpitch, int bx, int by,
                                          int shift, int s0, int s1, int s2, int s3) {
    uint8_t* r0 = (uint8_t*)flag + ((bx + 1) + (2 * (by + 1) + 0) * fpitch) * 2;
    uint8_t* r1 = (uint8_t*)flag + ((bx + 1) + (2 * (by + 1) + 1) * fpitch) * 2;
    r0[0] = clamp255(s0 >> shift); r0[1] = clamp255(s1 >> shift);
    r1[0] = clamp255(s2 >> shift); r1[1] = clamp255(s3 >> shift);
}
// scalar per-block tail; writes the same flag plane as store_band8 (vector band)
static void block_scalar(uchar2* flag, int fpitch, const uint8_t* f0, const uint8_t* f1,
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
    store_block(flag, fpitch, bx, by, shift, sum[0], sum[1], sum[2], sum[3]);
}

// single-pass unified analyze (parity templated + chunk rotation).
// Even blocks {bx, bx+2, bx+4, bx+6} come from chunk A = [x0, x0+32).
// Odd blocks {bx+1, bx+3, bx+5, bx+7} come from the 4-byte-shifted window
// [x0+4, x0+36), built with 2 ops per row: L = permute2x128(A, N, 0x21)
// (L.lo = A.hi, L.hi = B.lo) then alignr(L, A, 4) = A.lo[4:16]++A.hi[0:4]
// in lane0 and A.hi[4:16]++B.lo[0:4] in lane1 = contiguous [x0+4, x0+36).
// N = next chunk [x0+32, x0+64) is carried to the next iteration as the new A,
// halving the band's load traffic. On the LAST iteration N is loaded as the
// 4 bytes [x0+32, x0+36) only (the only B bytes alignr consumes), matching the
// old pass-1 read extent exactly.
// Scalar correspondence (cpu_analyze_frame in CombingAnalyze.cu):
//   A0[k]/A1[k]  f0/f1 row y+k of chunk [x0, x0+32)   <- scalar f0[x + (y+k)*pitch]
//                (scalar names it T0k (k even) / B0k (k odd) - top/bottom FIELD rows)
//   N0/N1        NEXT chunk [x0+32, x0+64), SIMD-only (chunk carry); renamed
//                from B0/B1 so the letter B stays reserved for the scalar
//                bottom-field meaning (T0k/B0k)
//   S0/S1        +4-byte-shifted window [x0+4, x0+36) for odd blocks (bx+1,3,..), SIMD-only
//   I0/I1        parity-interleaved rows = the args of the scalar's SECOND
//                calc_combe call (TFF: f1,f0,f1,f0.. = scalar T10,B00,T11,B01..;
//                BFF: f0,f1,f0,f1.. = scalar T00,B10,T01,B11..)
//   cP           combe of the Pure-f0 rows   = scalar's FIRST calc_combe (T00,B00,..)
//   cM           combe of the Mixed I0 rows  = scalar's SECOND calc_combe
//                (renamed from cA/cB so the letter B stays reserved for the
//                scalar bottom-field meaning, like the N0/N1 rename)
//   dT           top-field diff (even k, f0 vs f1)     = scalar sum[1]
//   dB           bottom-field diff (odd k)              = scalar sum[3]
//   scalar sum[0] (parity ? cP : cM), sum[2] (parity ? cM : cP) - see store_band8
template<bool PARITY>
void cpu_analyze_frame_avx2(uint8_t* __restrict__ flag_, int fpitch,
    const uint8_t* __restrict__ f0, const uint8_t* __restrict__ f1, int pitch, int nBlkX, int nBlkY, int shift) {
    uchar2* flag = (uchar2*)flag_;
    for (int by = 0; by < nBlkY - 1; ++by) {
        int y = by * DC_OVERLAP;
        int bx = 0;
        if (bx + 7 <= nBlkX - 2) {
            __m256i A0[8], A1[8];
            for (int k = 0; k < 8; ++k) {
                A0[k] = _mm256_loadu_si256((const __m256i*)(f0 + (size_t)(y + k) * pitch));
                A1[k] = _mm256_loadu_si256((const __m256i*)(f1 + (size_t)(y + k) * pitch));
            }
            for (; bx + 7 <= nBlkX - 2; bx += 8) {
                int x0 = bx * DC_OVERLAP;
                bool hasNext = (bx + 8 + 7 <= nBlkX - 2);
                __m256i N0[8], N1[8];
                for (int k = 0; k < 8; ++k) {
                    if (hasNext) {
                        N0[k] = _mm256_loadu_si256((const __m256i*)(f0 + (size_t)(y + k) * pitch + x0 + 32));
                        N1[k] = _mm256_loadu_si256((const __m256i*)(f1 + (size_t)(y + k) * pitch + x0 + 32));
                    } else {
                        // last iteration: only [x0+32, x0+36) is consumed by alignr;
                        // memcpy: unaligned + alias-safe 4-byte load
                        int b4;
                        std::memcpy(&b4, f0 + (size_t)(y + k) * pitch + x0 + 32, 4);
                        N0[k] = _mm256_castsi128_si256(_mm_cvtsi32_si128(b4));
                        std::memcpy(&b4, f1 + (size_t)(y + k) * pitch + x0 + 32, 4);
                        N1[k] = _mm256_castsi128_si256(_mm_cvtsi32_si128(b4));
                    }
                }
                // even group from A: lanes 0..3 = blocks bx, bx+2, bx+4, bx+6
                __m256i cP = combe32_sad(A0[0], A0[1], A0[2], A0[3], A0[4], A0[5], A0[6], A0[7]);
                __m256i I0[8];
                for (int k = 0; k < 8; ++k)
                    I0[k] = (k % 2 == 0) ? (PARITY ? A1[k] : A0[k]) : (PARITY ? A0[k] : A1[k]);
                __m256i cM = combe32_sad(I0[0], I0[1], I0[2], I0[3], I0[4], I0[5], I0[6], I0[7]);
                __m256i dT = diff32_sad(A0[0], A1[0], A0[2], A1[2], A0[4], A1[4], A0[6], A1[6]);
                __m256i dB = diff32_sad(A0[1], A1[1], A0[3], A1[3], A0[5], A1[5], A0[7], A1[7]);
                // even-group results kept in vector form for the band-8 pack epilogue
                // odd group from S = alignr(permute2x128(A, N, 0x21), A, 4) = [x0+4, x0+36)
                __m256i S0[8], S1[8];
                for (int k = 0; k < 8; ++k) {
                    __m256i L0 = _mm256_permute2x128_si256(A0[k], N0[k], 0x21);
                    __m256i L1 = _mm256_permute2x128_si256(A1[k], N1[k], 0x21);
                    S0[k] = _mm256_alignr_epi8(L0, A0[k], 4);
                    S1[k] = _mm256_alignr_epi8(L1, A1[k], 4);
                }
                __m256i cPs = combe32_sad(S0[0], S0[1], S0[2], S0[3], S0[4], S0[5], S0[6], S0[7]);
                __m256i I1[8];
                for (int k = 0; k < 8; ++k)
                    I1[k] = (k % 2 == 0) ? (PARITY ? S1[k] : S0[k]) : (PARITY ? S0[k] : S1[k]);
                __m256i cMs = combe32_sad(I1[0], I1[1], I1[2], I1[3], I1[4], I1[5], I1[6], I1[7]);
                __m256i dTs = diff32_sad(S0[0], S1[0], S0[2], S1[2], S0[4], S1[4], S0[6], S1[6]);
                __m256i dBs = diff32_sad(S0[1], S1[1], S0[3], S1[3], S0[5], S1[5], S0[7], S1[7]);
                store_band8<PARITY>(flag, fpitch, bx, by, shift, cP, cM, dT, dB, cPs, cMs, dTs, dBs);
                // carry N into A for the next iteration (harmless when it is the last)
                for (int k = 0; k < 8; ++k) { A0[k] = N0[k]; A1[k] = N1[k]; }
            }
        }
        // unified tail: both parities of blocks (bx += 1, not the old 2-step)
        for (; bx <= nBlkX - 2; ++bx)
            block_scalar(flag, fpitch, f0, f1, pitch, bx, by, shift, PARITY);
    }
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}

// ---- AVX2 cpu_clean_super (uchar2 only) ----
// if (prev.y <= thresh && cur.y <= thresh) cur.x = 0; copy otherwise.
// uchar2 = {x, y}: x low byte, y high byte of each u16 lane.
// y compare on extracted high bytes (srli_epi16 -> 0..255, signed-compare safe).
void cpu_clean_super_avx2(uint8_t* __restrict__ dst_,
    const uint8_t* __restrict__ prev_, const uint8_t* __restrict__ cur_,
    int width, int height, int pitch, int thresh) {
    uchar2* dst = (uchar2*)dst_;
    const uchar2* prev = (const uchar2*)prev_;
    const uchar2* cur = (const uchar2*)cur_;
    // y <= thresh  <=>  y < thresh+1  <=>  cmpgt(thresh+1, y); thresh+1 <= 256 fits i16
    // thresh is user-supplied: only the vector constant needs the value clamped to
    // [-1,255] (thresh<0 -> never clear, >255 -> always clear = scalar semantics for
    // u8 y; also avoids signed-overflow UB of thresh+1 at INT_MAX). The scalar tail
    // below intentionally keeps the raw thresh, textually identical to cpu_clean_super.
    const int thresh_c = thresh < 0 ? -1 : (thresh > 255 ? 255 : thresh);
    const __m256i vt1 = _mm256_set1_epi16((short)(thresh_c + 1));
    for (int y = 0; y < height; ++y) {
        const uchar2* pr = prev + y * pitch;
        const uchar2* cr = cur + y * pitch;
        uchar2* dr = dst + y * pitch;
        int x = 0;
        for (; x + 16 <= width; x += 16) {
            __m256i vp = _mm256_loadu_si256((const __m256i*)(pr + x));
            __m256i vc = _mm256_loadu_si256((const __m256i*)(cr + x));
            __m256i yp = _mm256_srli_epi16(vp, 8);   // high byte -> value 0..255
            __m256i yc = _mm256_srli_epi16(vc, 8);
            __m256i le = _mm256_and_si256(_mm256_cmpgt_epi16(vt1, yp), _mm256_cmpgt_epi16(vt1, yc));
            // le: 0xFFFF per u16 lane where both <= thresh; mask low byte only (x position)
            const __m256i bytemask = _mm256_set1_epi16(0x00FF);
            __m256i zero_mask = _mm256_and_si256(le, bytemask);
            __m256i out = _mm256_andnot_si256(zero_mask, vc);  // clear x where mask set
            _mm256_storeu_si256((__m256i*)(dr + x), out);
        }
        for (; x < width; ++x) {
            uchar2 v = cur[x + y * pitch];
            if (prev[x + y * pitch].y <= thresh && v.y <= thresh) {
                v.x = 0;
            }
            dst[x + y * pitch] = v;
        }
    }
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}

// ---- AVX2 cpu_remove_combe2 (uint8_t only) ----
// 32 px per iteration. score mask from 8 block scores (block = 4x4); uniform windows
// (all-below) take a copy fast path. BinomialMerge via u16 widen (exact).
// combe is uchar2 (2-byte stride): score = .x only (vector read via 16B load
// + 0x00FF and).
void cpu_remove_combe2_avx2(uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src, int width, int height, int pitch,
    const uint8_t* __restrict__ combe_, int c_pitch, int thcombe) {
    const uchar2* combe = (const uchar2*)combe_;
    // scores are u8 [0,255]: clamp thcombe to [0,256] so (short)(thcombe-1) is exact
    // for any user int (thcombe<=0 -> always above, >=256 -> never above), keeping the
    // vector mask identical to the scalar tail's `score >= thcombe`.
    thcombe = thcombe < 0 ? 0 : (thcombe > 256 ? 256 : thcombe);
    const __m256i v2 = _mm256_set1_epi16(2);
    for (int y = 0; y < height; ++y) {
        const uint8_t* sr = src + y * pitch;
        uint8_t* dr = dst + y * pitch;
        const uchar2* crow = combe + (y >> 2) * c_pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) {
            // score reads + mask build via SIMD (p3_mask_from_scores).
            // 8 scores at even byte offsets -> zero-extend .x -> cmpgt vs th-1 -> packs
            // -> movemask+popcnt for none, unpack-chain 4x replicate for the 32B mask.
            __m128i s16v = _mm_loadu_si128((const __m128i*)(crow + (x >> 2)));
            __m128i xsv = _mm_and_si128(s16v, _mm_set1_epi16(0x00FF));
            __m128i gev = _mm_cmpgt_epi16(xsv, _mm_set1_epi16((short)(thcombe - 1)));
            __m128i m8v = _mm_packs_epi16(gev, gev);
            unsigned none = 8 - (unsigned)__popcnt((unsigned)_mm_movemask_epi8(m8v) & 0xFF);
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
            // packus(s_lo, s_hi) + permute4x64(0xD8) yields the 32B output order
            // directly (low128 = s0's 16 bytes, high128 = s1's) - replaces the two
            // split packus+permute chains and the vinserti128 merge (5 ops -> 2 ops)
            __m256i pk = _mm256_packus_epi16(s0, s1);
            __m256i merged = _mm256_permute4x64_epi64(pk, 0xD8);
            __m256i out = _mm256_blendv_epi8(vb, merged, maskv);
            _mm256_storeu_si256((__m256i*)(dr + x), out);
        }
        // right-aligned overlapping chunk when width is a multiple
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
            unsigned none = 8 - (unsigned)__popcnt((unsigned)_mm_movemask_epi8(m8v) & 0xFF);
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
        for (; x < width; ++x) {
            int score = crow[x >> 2].x;
            if (score >= thcombe) {
                dr[x] = BinomialMerge(sr[x - pitch], sr[x], sr[x + pitch]);
            } else {
                dr[x] = sr[x];
            }
        }
    }
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}


template void cpu_analyze_frame_avx2<true>(uint8_t* flag_, int fpitch,
    const uint8_t* f0, const uint8_t* f1, int pitch, int nBlkX, int nBlkY, int shift);
template void cpu_analyze_frame_avx2<false>(uint8_t* flag_, int fpitch,
    const uint8_t* f0, const uint8_t* f1, int pitch, int nBlkX, int nBlkY, int shift);

// AVX2 kernels extracted from KFMFilterBase.cu
// Built as plain C++ with per-file AVX2 flags (DeblockAVX.cpp pattern).
#include "KFMVectorCompat.h"
#include "KFMFilterBaseAVX2.h"
#include <cstring>

// ---- AVX2 cpu_average (uchar4 only) ----
// floor((a+b)/2) per u8 lane via avg_epu8(a,b) - ((a^b)&1).
// (avg_epu8 rounds UP ((a+b+1)>>1); subtracting the LSB of a^b corrects odd sums exactly.)
void cpu_average_avx2(uint8_t* __restrict__ dst_, const uint8_t* __restrict__ src0_, const uint8_t* __restrict__ src1_, int width, int height, int pitch) {
    uchar4* dst = (uchar4*)dst_;
    const uchar4* src0 = (const uchar4*)src0_;
    const uchar4* src1 = (const uchar4*)src1_;
    const __m256i ones = _mm256_set1_epi8(1);
    for (int y = 0; y < height; ++y) {
        const uchar4* a0 = src0 + y * pitch;
        const uchar4* a1 = src1 + y * pitch;
        uchar4* dr = dst + y * pitch;
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            __m256i va = _mm256_loadu_si256((const __m256i*)(a0 + x));
            __m256i vb = _mm256_loadu_si256((const __m256i*)(a1 + x));
            // avg_epu8(a,b) - ((a^b)&1) == exact floor average (one op less than (a&b)+((a^b)>>1))
            __m256i avg = _mm256_sub_epi8(_mm256_avg_epu8(va, vb), _mm256_and_si256(_mm256_xor_si256(va, vb), ones));
            _mm256_storeu_si256((__m256i*)(dr + x), avg);
        }
        for (; x < width; ++x) {
            auto tmp = (to_int(a0[x]) + to_int(a1[x])) >> 1;
            dr[x] = VHelper<uchar4>::cast_to(tmp);
        }
    }
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}

// ---- AVX2 cpu_calc_combe (uchar4 only, i16 path) ----
// 8 uchar4-groups (32 bytes/row) per iteration, i16 path. combe = a + c*4 + e - (b+d)*3
// (|max| 1530, fits i16) over rows y-2..y+2 (UNCLAMPED reads like scalar); out = packus(abs(combe) >> 2).
void cpu_calc_combe_avx2(uint8_t* __restrict__ dst_, const uint8_t* __restrict__ src_, int width, int height, int pitch) {
    uchar4* dst = (uchar4*)dst_;
    const uchar4* src = (const uchar4*)src_;
    // 256-bit iteration (8 groups/iter, 32B/row). Two __m256i i16 halves per row
    // (16B load each, vpmovzxbw ymm converts all 16 bytes); combe math unchanged (i16);
    // abs via vpabsw (1 instr; 2 uops on SKL, 1 on ICL+); packus(t,t2)+permute4x64(0xD8)
    // packs both halves; 2x 16B stores.
    for (int y = 0; y < height; ++y) {
        const uchar4* rm2 = src + (y - 2) * pitch;
        const uchar4* rm1 = src + (y - 1) * pitch;
        const uchar4* r0 = src + y * pitch;
        const uchar4* rp1 = src + (y + 1) * pitch;
        const uchar4* rp2 = src + (y + 2) * pitch;
        uchar4* dr = dst + y * pitch;
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((const uint8_t*)rm2 + x * 4)));
            __m256i a2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((const uint8_t*)rm2 + x * 4 + 16)));
            __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((const uint8_t*)rm1 + x * 4)));
            __m256i b2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((const uint8_t*)rm1 + x * 4 + 16)));
            __m256i c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((const uint8_t*)r0 + x * 4)));
            __m256i c2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((const uint8_t*)r0 + x * 4 + 16)));
            __m256i d = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((const uint8_t*)rp1 + x * 4)));
            __m256i d2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((const uint8_t*)rp1 + x * 4 + 16)));
            __m256i e = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((const uint8_t*)rp2 + x * 4)));
            __m256i e2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((const uint8_t*)rp2 + x * 4 + 16)));
            __m256i bd = _mm256_add_epi16(b, d), bd2 = _mm256_add_epi16(b2, d2);
            __m256i combe = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(a, _mm256_slli_epi16(c, 2)), e), _mm256_add_epi16(bd, _mm256_slli_epi16(bd, 1)));
            __m256i combe2 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(a2, _mm256_slli_epi16(c2, 2)), e2), _mm256_add_epi16(bd2, _mm256_slli_epi16(bd2, 1)));
            __m256i t = _mm256_srai_epi16(_mm256_abs_epi16(combe), 2);
            __m256i t2 = _mm256_srai_epi16(_mm256_abs_epi16(combe2), 2);
            // packus(t, t2) + permute4x64(0xD8) -> low 128 = t bytes, high 128 = t2 bytes
            __m256i pk = _mm256_packus_epi16(t, t2);
            __m256i pp = _mm256_permute4x64_epi64(pk, 0xD8);
            _mm_storeu_si128((__m128i*)((uint8_t*)dr + x * 4), _mm256_castsi256_si128(pp));
            _mm_storeu_si128((__m128i*)((uint8_t*)dr + x * 4 + 16), _mm256_extracti128_si256(pp, 1));
        }
        for (; x < width; ++x) {
            int4 combe = CalcCombe(to_int(rm2[x]), to_int(rm1[x]), to_int(r0[x]), to_int(rp1[x]), to_int(rp2[x]));
            int4 tmp = clamp(combe >> 2, 0, 255);
            dr[x] = VHelper<uchar4>::cast_to(tmp);
        }
    }
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}
// ---- AVX2 cpu_extend_coef (uchar4 only) ----
// per-byte 3-row max via i32 widen; 32 bytes/iter. Caller pre-offsets pointers
// (dst = D+pitch, src = S+pitch, height = H-2) so src[(y-1)*pitch] is in-bounds.
void cpu_extend_coef_avx2(uint8_t* __restrict__ dst_, const uint8_t* __restrict__ src_, int width, int height, int pitch) {
    uchar4* dst = (uchar4*)dst_;
    const uchar4* src = (const uchar4*)src_;
    // byte-lane u8 max: all inputs are bytes (0..255), so max_epu8 == max_epi32
    // per element with no widen/pack machinery
    for (int y = 0; y < height; ++y) {
        const uint8_t* pa = (const uint8_t*)src + ((y - 1) * pitch) * 4;
        const uint8_t* pb = (const uint8_t*)src + (y * pitch) * 4;
        const uint8_t* pc = (const uint8_t*)src + ((y + 1) * pitch) * 4;
        uint8_t* q = (uint8_t*)dst + (y * pitch) * 4;
        int x = 0;
        for (; x + 32 <= width * 4; x += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(pa + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(pb + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(pc + x));
            _mm256_storeu_si256((__m256i*)(q + x), _mm256_max_epu8(a, _mm256_max_epu8(b, c)));
        }
        for (; x + 8 <= width * 4; x += 8) {
            __m128i a = _mm_loadl_epi64((const __m128i*)(pa + x));
            __m128i b = _mm_loadl_epi64((const __m128i*)(pb + x));
            __m128i c = _mm_loadl_epi64((const __m128i*)(pc + x));
            _mm_storel_epi64((__m128i*)(q + x), _mm_max_epu8(a, _mm_max_epu8(b, c)));
        }
        for (; x < width * 4; ++x) {
            q[x] = (uint8_t)max(max(pa[x], pb[x]), pc[x]);
        }
    }
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}
// ---- AVX2 cpu_merge_uvcoefs (u8, logUV=1 only) ----
// UV byte m covers Y pair (2i,2i+1): m = max(fU,fV) doubled via unpack+permute -> max into fY.
// 64 Y-bytes/iter.
void cpu_merge_uvcoefs_avx2(uint8_t* __restrict__ fY,
    const uint8_t* __restrict__ fU, const uint8_t* __restrict__ fV,
    int width, int height, int pitchY, int pitchUV) {
    for (int y = 0; y < height; ++y) {
        uint8_t* rY = fY + y * pitchY;
        const uint8_t* rU = fU + (y >> 1) * pitchUV;
        const uint8_t* rV = fV + (y >> 1) * pitchUV;
        int x = 0;
        for (; x + 64 <= width; x += 64) {
            __m256i u = _mm256_loadu_si256((const __m256i*)(rU + (x >> 1)));
            __m256i v = _mm256_loadu_si256((const __m256i*)(rV + (x >> 1)));
            __m256i m = _mm256_max_epu8(u, v);
            __m256i mlo = _mm256_unpacklo_epi8(m, m);
            __m256i mhi = _mm256_unpackhi_epi8(m, m);
            __m256i uvd0 = _mm256_permute2x128_si256(mlo, mhi, 0x20);
            __m256i uvd1 = _mm256_permute2x128_si256(mlo, mhi, 0x31);
            __m256i y0 = _mm256_loadu_si256((const __m256i*)(rY + x));
            __m256i y1 = _mm256_loadu_si256((const __m256i*)(rY + x + 32));
            _mm256_storeu_si256((__m256i*)(rY + x), _mm256_max_epu8(y0, uvd0));
            _mm256_storeu_si256((__m256i*)(rY + x + 32), _mm256_max_epu8(y1, uvd1));
        }
        for (; x < width; ++x) {
            int offUV = (x >> 1) + (y >> 1) * pitchUV;
            uint8_t m = fU[offUV] > fV[offUV] ? fU[offUV] : fV[offUV];
            rY[x] = rY[x] > m ? rY[x] : m;
        }
    }
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}
// ---- AVX2 cpu_apply_uvcoefs_420 (u8) ----
// 16 UV outputs/iter: adjacent-pair sums of 2 x 32B Y rows via and/srl_epi16, +2 >>2, packus.
void cpu_apply_uvcoefs_420_avx2(
    const uint8_t* __restrict__ fY, uint8_t* __restrict__ fU, uint8_t* __restrict__ fV,
    int widthUV, int heightUV, int pitchY, int pitchUV) {
    const __m256i v2 = _mm256_set1_epi16(2);
    const __m256i ones = _mm256_set1_epi8(1);   // signed side of maddubs
    for (int y = 0; y < heightUV; ++y) {
        const uint8_t* r0 = fY + (2 * y + 0) * pitchY;
        const uint8_t* r1 = fY + (2 * y + 1) * pitchY;
        uint8_t* ru = fU + y * pitchUV;
        uint8_t* rv = fV + y * pitchUV;
        int x = 0;
        for (; x + 16 <= widthUV; x += 16) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + 2 * x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + 2 * x));
            // maddubs(data, ones) = adjacent pair sums (max 510, no saturation)
            __m256i s0 = _mm256_maddubs_epi16(a, ones);
            __m256i s1 = _mm256_maddubs_epi16(b, ones);
            __m256i t = _mm256_add_epi16(_mm256_add_epi16(s0, s1), v2);
            t = _mm256_srli_epi16(t, 2);
            __m128i out8 = _mm_packus_epi16(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
            _mm_storeu_si128((__m128i*)(ru + x), out8);
            _mm_storeu_si128((__m128i*)(rv + x), out8);
        }
        for (; x < widthUV; ++x) {
            int v = r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1];
            uint8_t val = (uint8_t)((v + 2) >> 2);
            ru[x] = val;
            rv[x] = val;
        }
    }
    _mm256_zeroupper();   // clean upper-YMM before SSE-encoded caller code
}



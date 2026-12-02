// test_r017.cpp - TDD functional tests for AVX2 kernels: cpu_noise_clip / cpu_clean_super / cpu_average
// Scalar references are copied VERBATIM from KFM sources (DecombeUCF.cu / CombingAnalyze.cu / KFMFilterBase.cu).
// The AVX2 implementations under test are the exact code that will be integrated into KFM.
// Build: cl /O2 /EHsc /arch:AVX2 /I C:\tools\cuda124\v12.4\include test_r017.cpp
// Run:   test_r017.exe          (functional tests)
//        test_r017.exe bench    (throughput comparison)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cuda_runtime_api.h>
#include <vector_functions.h>
#include <immintrin.h>
#include <algorithm>
#include <windows.h>


// ---- host-side helpers matching nvcc semantics ----
typedef unsigned char uchar;
typedef unsigned short ushort;
// VectorFunctions.cuh:353 (verbatim body) - declared before refs that use it
static inline uchar4 VHelper_uchar4_cast_to(int4 a) {
    uchar4 r = { (uchar)a.x, (uchar)a.y, (uchar)a.z, (uchar)a.w };
    return r;
}
static inline int4 operator+(int4 a, int4 b) { int4 r = { a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w }; return r; }
static inline int4 operator-(int4 a, int4 b) { int4 r = { a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w }; return r; }
static inline int4 operator+(int4 a, int s) { int4 r = { a.x+s, a.y+s, a.z+s, a.w+s }; return r; }
static inline int4 operator>>(int4 a, int s) { int4 r = { a.x>>s, a.y>>s, a.z>>s, a.w>>s }; return r; }
static __device__ __host__ int4 to_int(uchar4 a) { int4 r = { a.x, a.y, a.z, a.w }; return r; }
static __device__ __host__ int4 clamp_i4(int4 v, int lo, int hi) {
  int4 r = { v.x < lo ? lo : (v.x > hi ? hi : v.x),
             v.y < lo ? lo : (v.y > hi ? hi : v.y),
             v.z < lo ? lo : (v.z > hi ? hi : v.z),
             v.w < lo ? lo : (v.w > hi ? hi : v.w) };
  return r;
}
static uint64_t g_state = 0x123456789abcdefull;
static inline uint64_t rnd() {
  g_state ^= g_state << 13; g_state ^= g_state >> 7; g_state ^= g_state << 17;
  return g_state;
}
static int g_fail = 0, g_total = 0;
static void report(const char* name, long long cases, int bad) {
  ++g_total;
  printf("  %-28s cases=%lld bad=%d %s\n", name, cases, bad, bad ? "FAIL" : "PASS");
  if (bad) ++g_fail;
}

// ============================================================
// SCALAR REFERENCES - copied VERBATIM from KFM source
// ============================================================

// DecombeUCF.cu:525
__host__ __device__ int dev_limitter_ref(int x, int nmin, int range) {
    return (x == 128)
        ? 128
        : ((x < 128)
            ? ((((127 - range) < x) & (x < (128 - nmin))) ? 0 : 56)
            : ((((128 + nmin) < x) & (x < (129 + range))) ? 255 : 199));
}

// DecombeUCF.cu:533 (renamed _ref)
void cpu_noise_clip_ref(uchar4* dst, const uchar4* src, const uchar4* noise,
    int width, int height, int pitch, int nmin, int range) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            auto s = (to_int(src[x + y * pitch]) - to_int(noise[x + y * pitch]) + 256) >> 1;
            int4 tmp = {
              dev_limitter_ref(s.x, nmin, range),
              dev_limitter_ref(s.y, nmin, range),
              dev_limitter_ref(s.z, nmin, range),
              dev_limitter_ref(s.w, nmin, range)
            };
            dst[x + y * pitch] = VHelper_uchar4_cast_to(tmp);
        }
    }
}

// CombingAnalyze.cu:527 (renamed _ref)
void cpu_clean_super_ref(uchar2* __restrict dst,
    const uchar2* __restrict prev, const uchar2* __restrict cur,
    int width, int height, int pitch, int thresh) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            uchar2 v = cur[x + y * pitch];
            if (prev[x + y * pitch].y <= thresh && v.y <= thresh) {
                v.x = 0;
            }
            dst[x + y * pitch] = v;
        }
    }
}

// KFMFilterBase.cu:264 (renamed _ref)
void cpu_average_ref(uchar4* dst, const uchar4* __restrict src0, const uchar4* __restrict src1, int width, int height, int pitch) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            auto tmp = (to_int(src0[x + y * pitch]) + to_int(src1[x + y * pitch])) >> 1;
            dst[x + y * pitch] = VHelper_uchar4_cast_to(tmp);
        }
    }
}

// ============================================================
// AVX2 IMPLEMENTATIONS UNDER TEST (to be integrated into KFM)
// ============================================================

// amt_limitter8: dev_limitter for 8 int32 lanes in __m256i.
// Piecewise: x==128 -> 128; x<128: ((127-range)<x)&(x<128-nmin) ? 0 : 56
//            x>128: ((128+nmin)<x)&(x<(129+range)) ? 255 : 199
// Implemented with compares + blends (no branches).
static inline __m256i amt_limitter8(__m256i x, __m256i nmin8, __m256i range8) {
    const __m256i v128  = _mm256_set1_epi32(128);
    const __m256i v127  = _mm256_set1_epi32(127);
    const __m256i v129  = _mm256_set1_epi32(129);
    const __m256i v56   = _mm256_set1_epi32(56);
    const __m256i v199  = _mm256_set1_epi32(199);
    const __m256i v255  = _mm256_set1_epi32(255);
    const __m256i v0    = _mm256_setzero_si256();

    // below branch: (127-range) < x AND x < 128-nmin  -> 0 else 56   (only for x<128)
    __m256i lo_bound = _mm256_sub_epi32(v127, range8);   // 127 - range
    __m256i hi_bound = _mm256_sub_epi32(v128, nmin8);    // 128 - nmin
    __m256i cond_lo  = _mm256_and_si256(
        _mm256_cmpgt_epi32(x, lo_bound), _mm256_cmpgt_epi32(hi_bound, x));
    __m256i below    = _mm256_blendv_epi8(v56, v0, cond_lo);       // x<128 result

    // above branch: (128+nmin) < x AND x < 129+range -> 255 else 199 (only for x>128)
    __m256i lo_bound2 = _mm256_add_epi32(v128, nmin8);   // 128 + nmin
    __m256i hi_bound2 = _mm256_add_epi32(v129, range8);  // 129 + range
    __m256i cond_hi   = _mm256_and_si256(
        _mm256_cmpgt_epi32(x, lo_bound2), _mm256_cmpgt_epi32(hi_bound2, x));
    __m256i above     = _mm256_blendv_epi8(v199, v255, cond_hi);   // x>128 result

    // select: x<128 -> below; x>128 -> above; x==128 -> 128
    __m256i is_below = _mm256_cmpgt_epi32(v128, x);                // x < 128
    __m256i res      = _mm256_blendv_epi8(above, below, is_below); // pick below/above
    res = _mm256_blendv_epi8(res, v128, _mm256_cmpeq_epi32(x, v128));
    return res;
}

// amt_limitter16: same piecewise for 16 i16 lanes (values fit i16: x in [0,255],
// bounds in [-1,256]).
static inline __m256i amt_limitter16(__m256i x, __m256i nmin16, __m256i range16) {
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


// amt_noise_clip_avx2: 16 uchar4 (64 bytes) per iteration, u16-widen path.
// s = (to_int(src) - to_int(noise) + 256) >> 1 fits i16 (range [0,255]); limitter in i16.
void amt_noise_clip_avx2(uchar4* dst, const uchar4* src, const uchar4* noise,
    int width, int height, int pitch, int nmin, int range) {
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
                __m256i lim_lo = amt_limitter16(wl, vnmin, vrange);
                __m256i ws2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(shi), _mm256_cvtepu8_epi16(nhi)), v256);
                __m256i wl2 = _mm256_srai_epi16(ws2, 1);
                __m256i lim_hi = amt_limitter16(wl2, vnmin, vrange);
                // pack each 16 u16 -> 16 u8 (per-lane packus + unpacklo fix) = 4 px per half
                __m256i pklo = _mm256_packus_epi16(lim_lo, lim_lo);
                __m128i flo = _mm_unpacklo_epi64(_mm256_castsi256_si128(pklo), _mm256_extracti128_si256(pklo, 1));
                __m256i pkhi = _mm256_packus_epi16(lim_hi, lim_hi);
                __m128i fhi = _mm_unpacklo_epi64(_mm256_castsi256_si128(pkhi), _mm256_extracti128_si256(pkhi, 1));
                out[c] = _mm256_set_m128i(fhi, flo);  // 32 bytes = 8 px of this chunk
            }
            _mm256_storeu_si256((__m256i*)(dr + x), out[0]);
            _mm256_storeu_si256((__m256i*)(dr + x + 8), out[1]);
        }
        // scalar tail
        for (; x < width; ++x) {
            auto s = (to_int(sr[x]) - to_int(nr[x]) + 256) >> 1;
            int4 tmp = { dev_limitter_ref(s.x, nmin, range), dev_limitter_ref(s.y, nmin, range),
                         dev_limitter_ref(s.z, nmin, range), dev_limitter_ref(s.w, nmin, range) };
            dr[x] = VHelper_uchar4_cast_to(tmp);
        }
    }
}

// amt_clean_super_avx2: 32 bytes (16 uchar2) per iteration.
// if (prev.y <= thresh && cur.y <= thresh) cur.x = 0; copy otherwise.
// uchar2 = {x, y}: x low byte, y high byte of each u16 lane.
// y compare done on extracted high bytes (srli_epi16 -> value 0..255, safe for signed cmp).
void amt_clean_super_avx2(uchar2* __restrict dst,
    const uchar2* __restrict prev, const uchar2* __restrict cur,
    int width, int height, int pitch, int thresh) {
    // y <= thresh  <=>  y < thresh+1  <=>  cmpgt(thresh+1, y); thresh+1 <= 256 fits i16
    const __m256i vt1 = _mm256_set1_epi16((short)(thresh + 1));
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
        // scalar tail
        for (; x < width; ++x) {
            uchar2 v = cr[x];
            if (pr[x].y <= thresh && v.y <= thresh) v.x = 0;
            dr[x] = v;
        }
    }
}

// amt_average_avx2: 32 bytes (8 uchar4) per iteration with the exact per-byte identity
// floor((a+b)/2) = (a & b) + ((a ^ b) >> 1)   (byte-wise shift: srli_epi16 + 0x7F mask)
void amt_average_avx2(uchar4* dst, const uchar4* __restrict src0, const uchar4* __restrict src1, int width, int height, int pitch) {
    const __m256i mask7f = _mm256_set1_epi16(0x7F7F);
    for (int y = 0; y < height; ++y) {
        const uchar4* a0 = src0 + y * pitch;
        const uchar4* a1 = src1 + y * pitch;
        uchar4* dr = dst + y * pitch;
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            __m256i va = _mm256_loadu_si256((const __m256i*)(a0 + x));
            __m256i vb = _mm256_loadu_si256((const __m256i*)(a1 + x));
            __m256i andv = _mm256_and_si256(va, vb);
            __m256i xorv = _mm256_xor_si256(va, vb);
            __m256i half = _mm256_and_si256(_mm256_srli_epi16(xorv, 1), mask7f);
            __m256i avg = _mm256_add_epi8(andv, half);
            _mm256_storeu_si256((__m256i*)(dr + x), avg);
        }
        // scalar tail
        for (; x < width; ++x) {
            auto tmp = (to_int(a0[x]) + to_int(a1[x])) >> 1;
            dr[x] = VHelper_uchar4_cast_to(tmp);
        }
    }
}


// ============================================================
// TESTS
// ============================================================

static bool eq4(const int4& a, const int4& b) { return a.x==b.x && a.y==b.y && a.z==b.z && a.w==b.w; }
static void print4(const char* tag, const int4& v) { printf("    %s = {%d,%d,%d,%d}\n", tag, v.x, v.y, v.z, v.w); }

static bool buf_eq(const unsigned char* a, const unsigned char* b, int n, int& firstbad) {
    for (int i = 0; i < n; ++i) if (a[i] != b[i]) { firstbad = i; return false; }
    firstbad = -1; return true;
}

// limitter value-level: exhaustive boundaries + parameter sweep + random
static void test_limitter() {
    int bad = 0; long long cases = 0;
    int nmins[]  = { 0, 1, 2, 4, 8, 16, 32, 64, 127, 128 };
    int ranges[] = { 0, 1, 2, 4, 8, 16, 32, 64, 127, 128 };
    // x sweep over full plausible domain for each (nmin, range) pair
    for (int ni = 0; ni < 10; ++ni) for (int ri = 0; ri < 10; ++ri) {
        int nmin = nmins[ni], range = ranges[ri];
        for (int x = -300; x <= 600; ++x) {
            __m256i vx = _mm256_set1_epi32(x);
            __m256i vn = _mm256_set1_epi32(nmin);
            __m256i vr = _mm256_set1_epi32(range);
            int4 got; _mm256_storeu_si256((__m256i*)&got, amt_limitter8(vx, vn, vr));
            int expv = dev_limitter_ref(x, nmin, range);
            ++cases;
            if (got.x != expv) { if (++bad <= 3) printf("    x=%d nmin=%d range=%d simd=%d scalar=%d\n", x, nmin, range, got.x, expv); }
        }
    }
    report("limitter (value-level)", cases, bad);
}

// noise_clip frame-level: random buffers, multiple pitches/widths (incl. non-multiple-of-8), edge params
static void test_noise_clip() {
    int bad = 0; long long cases = 0;
    int widths[] = { 1, 3, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 480 };
    int pitches[] = { 480, 512, 481, 504 };  // aligned + odd
    int heights = 12;
    int paramsets[][2] = { {0,0}, {1,0}, {0,1}, {8,8}, {16,32}, {64,127}, {128,128}, {2,120} };
    size_t bufsz = 504 * (heights + 2) * sizeof(uchar4) + 256;
    unsigned char *src = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *noi = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d1  = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d2  = (unsigned char*)_aligned_malloc(bufsz, 32);
    for (int wi = 0; wi < 13; ++wi) {
        int width = widths[wi];
        for (int pi = 0; pi < 4; ++pi) {
            int pitch = pitches[pi];
            for (int ps = 0; ps < 8; ++ps) {
                int nmin = paramsets[ps][0], range = paramsets[ps][1];
                // random fill (uniform u8 covers all reachable s values since s=(a-b+256)>>1 in [-127..255+127]/2 range)
                for (size_t i = 0; i < bufsz / 4; ++i) ((uint32_t*)src)[i] = (uint32_t)rnd();
                for (size_t i = 0; i < bufsz / 4; ++i) ((uint32_t*)noi)[i] = (uint32_t)rnd();
                memset(d1, 0xAA, bufsz); memset(d2, 0xAA, bufsz);
                cpu_noise_clip_ref((uchar4*)d1, (const uchar4*)src, (const uchar4*)noi, width, heights, pitch, nmin, range);
                amt_noise_clip_avx2((uchar4*)d2, (const uchar4*)src, (const uchar4*)noi, width, heights, pitch, nmin, range);
                ++cases;
                int firstbad;
                if (!buf_eq(d1, d2, (int)bufsz, firstbad)) {
                    ++bad;
                    if (bad <= 2) {
                        int px = firstbad / 4;
                        printf("    mismatch w=%d pitch=%d nmin=%d range=%d firstbad@byte %d px=%d: d1=%02x d2=%02x src=%02x%02x%02x%02x noi=%02x%02x%02x%02x\n",
                            width, pitch, nmin, range, firstbad, px,
                            d1[firstbad], d2[firstbad],
                            src[px*4], src[px*4+1], src[px*4+2], src[px*4+3],
                            noi[px*4], noi[px*4+1], noi[px*4+2], noi[px*4+3]);
                    }
                }
            }
        }
    }
    _aligned_free(src); _aligned_free(noi); _aligned_free(d1); _aligned_free(d2);
    report("noise_clip (frame-level)", cases, bad);
}

// clean_super frame-level: thresh edges + structured patterns
static void test_clean_super() {
    int bad = 0; long long cases = 0;
    int widths[] = { 1, 15, 16, 17, 31, 32, 33, 100, 480 };
    int pitches[] = { 480, 512, 481, 496 };
    int heights = 8;
    int threshes[] = { 0, 1, 127, 128, 254, 255 };
    size_t bufsz = 512 * (heights + 2) * sizeof(uchar2) + 256;
    unsigned char *pre = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *cur = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d1  = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d2  = (unsigned char*)_aligned_malloc(bufsz, 32);
    for (int wi = 0; wi < 9; ++wi) {
        int width = widths[wi];
        for (int pi = 0; pi < 4; ++pi) {
            int pitch = pitches[pi];
            for (int ti = 0; ti < 6; ++ti) {
                int thresh = threshes[ti];
                for (size_t i = 0; i < bufsz / 4; ++i) ((uint32_t*)pre)[i] = (uint32_t)rnd();
                for (size_t i = 0; i < bufsz / 4; ++i) ((uint32_t*)cur)[i] = (uint32_t)rnd();
                memset(d1, 0xAA, bufsz); memset(d2, 0xAA, bufsz);
                cpu_clean_super_ref((uchar2*)d1, (const uchar2*)pre, (const uchar2*)cur, width, heights, pitch, thresh);
                amt_clean_super_avx2((uchar2*)d2, (const uchar2*)pre, (const uchar2*)cur, width, heights, pitch, thresh);
                ++cases;
                int firstbad;
                if (!buf_eq(d1, d2, (int)bufsz, firstbad)) { ++bad; if (bad <= 2) printf("    mismatch w=%d pitch=%d thresh=%d @byte %d\n", width, pitch, thresh, firstbad); }
            }
        }
    }
    // boundary-heavy structured: y values exactly at thresh
    for (int t = 0; t <= 255; t += 51) {
        for (int yv = t - 1; yv <= t + 1; ++yv) {
            if (yv < 0 || yv > 255) continue;
            for (size_t i = 0; i < bufsz / 2; ++i) {
                uchar2 p2 = { (uchar)rnd(), (uchar)yv };
                uchar2 c2 = { (uchar)rnd(), (uchar)yv };
                ((uchar2*)pre)[i] = p2;
                ((uchar2*)cur)[i] = c2;
            }
            memset(d1, 0, bufsz); memset(d2, 0, bufsz);
            cpu_clean_super_ref((uchar2*)d1, (const uchar2*)pre, (const uchar2*)cur, 480, 8, 480, t);
            amt_clean_super_avx2((uchar2*)d2, (const uchar2*)pre, (const uchar2*)cur, 480, 8, 480, t);
            ++cases;
            int firstbad;
            if (!buf_eq(d1, d2, (int)bufsz, firstbad)) { ++bad; if (bad <= 2) printf("    boundary mismatch thresh=%d yv=%d @byte %d\n", t, yv, firstbad); }
        }
    }
    _aligned_free(pre); _aligned_free(cur); _aligned_free(d1); _aligned_free(d2);
    report("clean_super (frame-level)", cases, bad);
}

// average frame-level: exhaustive per-lane pair patterns + random
static void test_average() {
    int bad = 0; long long cases = 0;
    int widths[] = { 1, 15, 16, 17, 31, 32, 33, 100, 480 };
    int pitches[] = { 480, 512, 481, 496 };
    int heights = 8;
    size_t bufsz = 512 * (heights + 2) * sizeof(uchar4) + 256;
    unsigned char *s0 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *s1 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d1 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d2 = (unsigned char*)_aligned_malloc(bufsz, 32);
    // exhaustive lane pairs: iterate all 65536 (a,b) u8 pairs across lane positions
    for (long long pair = 0; pair < 65536; pair += 37) {  // stride for speed; full sweep of key ranges below
        int a = (int)(pair >> 8), b = (int)(pair & 0xFF);
        for (size_t i = 0; i < bufsz / 4; ++i) {
            uchar4 v0 = { (uchar)((a + i) & 0xFF), (uchar)(a & 0xFF), (uchar)((a ^ i) & 0xFF), (uchar)(a & 0xFF) };
            uchar4 v1 = { (uchar)(b & 0xFF), (uchar)((b + i) & 0xFF), (uchar)(b & 0xFF), (uchar)((b ^ i) & 0xFF) };
            ((uchar4*)s0)[i] = v0;
            ((uchar4*)s1)[i] = v1;
        }
        memset(d1, 0, bufsz); memset(d2, 0, bufsz);
        cpu_average_ref((uchar4*)d1, (const uchar4*)s0, (const uchar4*)s1, 480, heights, 480);
        amt_average_avx2((uchar4*)d2, (const uchar4*)s0, (const uchar4*)s1, 480, heights, 480);
        ++cases;
        int firstbad;
        if (!buf_eq(d1, d2, (int)bufsz, firstbad)) { ++bad; if (bad <= 3) printf("    pair a=%d b=%d @byte %d\n", a, b, firstbad); }
    }
    // every (a,b) pair in one buffer: a sweeps bytes 0-255 as position, b = position^0xFF
    for (size_t i = 0; i < bufsz / 4; ++i) {
        uchar4 v0 = { (uchar)(i & 0xFF), (uchar)((i >> 8) & 0xFF), (uchar)((i * 7) & 0xFF), (uchar)((i * 13) & 0xFF) };
        uchar4 v1 = { (uchar)(255 - (i & 0xFF)), (uchar)(255 - ((i >> 8) & 0xFF)), (uchar)((i * 3) & 0xFF), (uchar)((i * 11) & 0xFF) };
        ((uchar4*)s0)[i] = v0;
        ((uchar4*)s1)[i] = v1;
    }
    memset(d1, 0, bufsz); memset(d2, 0, bufsz);
    cpu_average_ref((uchar4*)d1, (const uchar4*)s0, (const uchar4*)s1, 480, heights, 480);
    amt_average_avx2((uchar4*)d2, (const uchar4*)s0, (const uchar4*)s1, 480, heights, 480);
    ++cases;
    int firstbad;
    if (!buf_eq(d1, d2, (int)bufsz, firstbad)) { ++bad; printf("    sweep mismatch @byte %d\n", firstbad); }
    for (int wi = 0; wi < 9; ++wi) {
        int width = widths[wi];
        for (int pi = 0; pi < 4; ++pi) {
            int pitch = pitches[pi];
            for (size_t i = 0; i < bufsz / 4; ++i) ((uint32_t*)s0)[i] = (uint32_t)rnd();
            for (size_t i = 0; i < bufsz / 4; ++i) ((uint32_t*)s1)[i] = (uint32_t)rnd();
            memset(d1, 0x77, bufsz); memset(d2, 0x77, bufsz);
            cpu_average_ref((uchar4*)d1, (const uchar4*)s0, (const uchar4*)s1, width, heights, pitch);
            amt_average_avx2((uchar4*)d2, (const uchar4*)s0, (const uchar4*)s1, width, heights, pitch);
            ++cases;
            if (!buf_eq(d1, d2, (int)bufsz, firstbad)) { ++bad; if (bad <= 2) printf("    random mismatch w=%d pitch=%d @byte %d\n", width, pitch, firstbad); }
        }
    }
    _aligned_free(s0); _aligned_free(s1); _aligned_free(d1); _aligned_free(d2);
    report("average (frame-level)", cases, bad);
}

// ---- bench mode ----
static double now_ms() {
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return 1000.0 * t.QuadPart / f.QuadPart;
}
static void bench() {
    const int W = 480, H = 270, P = 512;  // ~1440x1080 UV plane scale
    size_t bufsz = (size_t)P * (H + 2) * 4 + 256;
    unsigned char *s0 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *s1 = (unsigned char*)_aligned_malloc(bufsz, 32);
    unsigned char *d = (unsigned char*)_aligned_malloc(bufsz, 32);
    for (size_t i = 0; i < bufsz / 4; ++i) ((uint32_t*)s0)[i] = (uint32_t)rnd();
    for (size_t i = 0; i < bufsz / 4; ++i) ((uint32_t*)s1)[i] = (uint32_t)rnd();
    const int iters = 200;
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) cpu_noise_clip_ref((uchar4*)d, (const uchar4*)s0, (const uchar4*)s1, W, H, P, 8, 8);
    double t1 = now_ms();
    for (int i = 0; i < iters; ++i) amt_noise_clip_avx2((uchar4*)d, (const uchar4*)s0, (const uchar4*)s1, W, H, P, 8, 8);
    double t2 = now_ms();
    printf("noise_clip: scalar %.1f ms  avx2 %.1f ms  (%.2fx)\n", t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1));
    t0 = now_ms();
    for (int i = 0; i < iters; ++i) cpu_clean_super_ref((uchar2*)d, (const uchar2*)s0, (const uchar2*)s1, W, H, P, 8);
    t1 = now_ms();
    for (int i = 0; i < iters; ++i) amt_clean_super_avx2((uchar2*)d, (const uchar2*)s0, (const uchar2*)s1, W, H, P, 8);
    t2 = now_ms();
    printf("clean_super: scalar %.1f ms  avx2 %.1f ms  (%.2fx)\n", t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1));
    t0 = now_ms();
    for (int i = 0; i < iters; ++i) cpu_average_ref((uchar4*)d, (const uchar4*)s0, (const uchar4*)s1, W, H, P);
    t1 = now_ms();
    for (int i = 0; i < iters; ++i) amt_average_avx2((uchar4*)d, (const uchar4*)s0, (const uchar4*)s1, W, H, P);
    t2 = now_ms();
    printf("average: scalar %.1f ms  avx2 %.1f ms  (%.2fx)\n", t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1));
    _aligned_free(s0); _aligned_free(s1); _aligned_free(d);
}

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "bench")) { bench(); return 0; }
    printf("r017 functional tests (AVX2 vs scalar references)\n");
    test_limitter();
    test_noise_clip();
    test_clean_super();
    test_average();
    printf("\n%s (%d test groups, %d failed)\n", g_fail ? "TESTS_FAILED" : "ALL_TESTS_PASSED", g_total, g_fail);
    return g_fail ? 1 : 0;
}

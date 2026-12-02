// test_r025.cpp - verify external speed-review claims (calc_combe 256-bit, noise pack, avg)
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <chrono>
#include <immintrin.h>
typedef unsigned char uchar;
struct uchar4x { uint8_t x, y, z, w; };
typedef uint32_t u32g;
static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static inline uint64_t rnd() { g_state ^= g_state << 13; g_state ^= g_state >> 7; g_state ^= g_state << 17; return g_state; }
static inline int lane(u32g g, int j) { return (g >> (8*j)) & 0xFF; }
static inline u32g g_make(int l0, int l1, int l2, int l3) { return (u32g)((l0&0xFF)|((l1&0xFF)<<8)|((l2&0xFF)<<16)|((u32g)(l3&0xFF)<<24)); }
static inline int clamp255(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }
struct I4 { int x, y, z, w; };
static inline I4 add4(I4 a, I4 b) { return { a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w }; }
static inline I4 sub4(I4 a, I4 b) { return { a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w }; }
static inline I4 sll4(I4 a, int n) { return { a.x<<n, a.y<<n, a.z<<n, a.w<<n }; }
static inline I4 abs4(I4 a) { return { abs(a.x), abs(a.y), abs(a.z), abs(a.w) }; }

// scalar reference (cpu_calc_combe semantics)
static void cc_scalar(uchar4x* dst, const uchar4x* src, int width, int height, int pitch) {
    for (int y = 0; y < height; ++y) {
        const u32g* rm2 = (const u32g*)(src + (y-2)*pitch);
        const u32g* rm1 = (const u32g*)(src + (y-1)*pitch);
        const u32g* r0  = (const u32g*)(src + (y+0)*pitch);
        const u32g* rp1 = (const u32g*)(src + (y+1)*pitch);
        const u32g* rp2 = (const u32g*)(src + (y+2)*pitch);
        u32g* dr = (u32g*)(dst + y*pitch);
        for (int x = 0; x < width; ++x) {
            I4 a = { lane(rm2[x],0), lane(rm2[x],1), lane(rm2[x],2), lane(rm2[x],3) };
            I4 b = { lane(rm1[x],0), lane(rm1[x],1), lane(rm1[x],2), lane(rm1[x],3) };
            I4 c = { lane(r0[x],0),  lane(r0[x],1),  lane(r0[x],2),  lane(r0[x],3) };
            I4 d = { lane(rp1[x],0), lane(rp1[x],1), lane(rp1[x],2), lane(rp1[x],3) };
            I4 e = { lane(rp2[x],0), lane(rp2[x],1), lane(rp2[x],2), lane(rp2[x],3) };
            I4 cb = sub4(add4(add4(a, sll4(c,2)), e), add4(sll4(add4(b,d),1), add4(b,d)));
            I4 ab = abs4(cb);
            dr[x] = g_make(clamp255(ab.x>>2), clamp255(ab.y>>2), clamp255(ab.z>>2), clamp255(ab.w>>2));
        }
    }
}

// Part H: noise_clip r025 (fork form, r025 pack unification)
static int devlim(int x, int nmin, int range) {
    return (x == 128)
        ? 128
        : ((x < 128)
            ? ((((127 - range) < x) & (x < (128 - nmin))) ? 0 : 56)
            : ((((128 + nmin) < x) & (x < (129 + range))) ? 255 : 199));
}
static __m256i lim16(__m256i x, __m256i nmin16, __m256i range16) {
    const __m256i v128 = _mm256_set1_epi16(128);
    const __m256i v127 = _mm256_set1_epi16(127);
    const __m256i v129 = _mm256_set1_epi16(129);
    const __m256i v56 = _mm256_set1_epi16(56);
    const __m256i v199 = _mm256_set1_epi16(199);
    const __m256i v255 = _mm256_set1_epi16(255);
    const __m256i v0 = _mm256_setzero_si256();
    __m256i lo_bound = _mm256_sub_epi16(v127, range16);
    __m256i hi_bound = _mm256_sub_epi16(v128, nmin16);
    __m256i cond_lo = _mm256_and_si256(_mm256_cmpgt_epi16(x, lo_bound), _mm256_cmpgt_epi16(hi_bound, x));
    __m256i below = _mm256_blendv_epi8(v56, v0, cond_lo);
    __m256i lo_bound2 = _mm256_add_epi16(v128, nmin16);
    __m256i hi_bound2 = _mm256_add_epi16(v129, range16);
    __m256i cond_hi = _mm256_and_si256(_mm256_cmpgt_epi16(x, lo_bound2), _mm256_cmpgt_epi16(hi_bound2, x));
    __m256i above = _mm256_blendv_epi8(v199, v255, cond_hi);
    __m256i is_below = _mm256_cmpgt_epi16(v128, x);
    __m256i res = _mm256_blendv_epi8(above, below, is_below);
    return _mm256_blendv_epi8(res, v128, _mm256_cmpeq_epi16(x, v128));
}
static void nc_r025(uchar4x* dst, const uchar4x* src, const uchar4x* noise, int width, int height, int pitch, int nmin, int range) {
    const __m256i v256 = _mm256_set1_epi16(256);
    const __m256i vnmin = _mm256_set1_epi16((short)nmin);
    const __m256i vrange = _mm256_set1_epi16((short)range);
    for (int y = 0; y < height; ++y) {
        const uchar4x* sr = src + y * pitch;
        const uchar4x* nr = noise + y * pitch;
        uchar4x* dr = dst + y * pitch;
        int x = 0;
        for (; x + 16 <= width; x += 16) {
            __m256i vs[2] = { _mm256_loadu_si256((const __m256i*)(sr + x)), _mm256_loadu_si256((const __m256i*)(sr + x + 8)) };
            __m256i vn[2] = { _mm256_loadu_si256((const __m256i*)(nr + x)), _mm256_loadu_si256((const __m256i*)(nr + x + 8)) };
            __m256i out[2];
            for (int c = 0; c < 2; ++c) {
                __m128i slo = _mm256_castsi256_si128(vs[c]); __m128i shi = _mm256_extracti128_si256(vs[c], 1);
                __m128i nlo = _mm256_castsi256_si128(vn[c]); __m128i nhi = _mm256_extracti128_si256(vn[c], 1);
                __m256i ws = _mm256_add_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(slo), _mm256_cvtepu8_epi16(nlo)), v256);
                __m256i llo = lim16(_mm256_srai_epi16(ws, 1), vnmin, vrange);
                __m256i ws2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(shi), _mm256_cvtepu8_epi16(nhi)), v256);
                __m256i lhi = lim16(_mm256_srai_epi16(ws2, 1), vnmin, vrange);
                // r025: packus(llo, lhi) + permute4x64(0xD8) -> low128 = llo bytes, high128 = lhi bytes
                __m256i pk = _mm256_packus_epi16(llo, lhi);
                __m256i pp = _mm256_permute4x64_epi64(pk, 0xD8);
                __m128i flo = _mm256_castsi256_si128(pp);
                __m128i fhi = _mm256_extracti128_si256(pp, 1);
                out[c] = _mm256_set_m128i(fhi, flo);
            }
            _mm256_storeu_si256((__m256i*)(dr + x), out[0]);
            _mm256_storeu_si256((__m256i*)(dr + x + 8), out[1]);
        }
        for (; x < width; ++x) {
            for (int j = 0; j < 4; ++j) {
                int s = (((uint8_t*)&sr[x])[j] - ((uint8_t*)&nr[x])[j] + 256) >> 1;
                ((uint8_t*)&dr[x])[j] = (uint8_t)devlim(s, nmin, range);
            }
        }
    }
}

// Part I: average r025 full kernel (fork form)
static void av_r025(uchar4x* dst, const uchar4x* s0, const uchar4x* s1, int width, int height, int pitch) {
    const __m256i ones = _mm256_set1_epi8(1);
    for (int y = 0; y < height; ++y) {
        const uchar4x* a0 = s0 + y * pitch;
        const uchar4x* a1 = s1 + y * pitch;
        uchar4x* dr = dst + y * pitch;
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            __m256i va = _mm256_loadu_si256((const __m256i*)(a0 + x));
            __m256i vb = _mm256_loadu_si256((const __m256i*)(a1 + x));
            // r025: avg_epu8(a,b) - ((a^b)&1) == exact floor average
            __m256i av = _mm256_sub_epi8(_mm256_avg_epu8(va, vb), _mm256_and_si256(_mm256_xor_si256(va, vb), ones));
            _mm256_storeu_si256((__m256i*)(dr + x), av);
        }
        for (; x < width; ++x) {
            for (int j = 0; j < 4; ++j)
                ((uint8_t*)&dr[x])[j] = (uint8_t)((((uint8_t*)&a0[x])[j] + ((uint8_t*)&a1[x])[j]) >> 1);
        }
    }
}

int main() {
    int fail = 0;
    // Part H: noise_clip r025 vs devlim scalar (fork form)
    {
        const int widths[] = { 1, 5, 15, 16, 17, 31, 32, 33, 40 };
        const int nmins[] = { 10, 90 }; const int ranges[] = { 30, 100 };
        for (int wi = 0; wi < 9; ++wi) for (int ni = 0; ni < 2; ++ni) for (int ri = 0; ri < 2; ++ri) {
            int width = widths[wi], height = 6, pitch = width + 3, nmin = nmins[ni], range = ranges[ri];
            std::vector<uchar4x> src((size_t)pitch * height), noise((size_t)pitch * height);
            for (size_t i = 0; i < src.size(); ++i) { uint8_t r1 = rnd()&0xFF, r2 = rnd()&0xFF; src[i] = { r1,r1,r1,r1 }; noise[i] = { r2,r2,r2,r2 }; }
            std::vector<uchar4x> d1(src.size()), d2(src.size());
            for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x)
                for (int j = 0; j < 4; ++j) {
                    int s = (((uint8_t*)&src[y*pitch+x])[j] - ((uint8_t*)&noise[y*pitch+x])[j] + 256) >> 1;
                    ((uint8_t*)&d1[y*pitch+x])[j] = (uint8_t)devlim(s, nmin, range);
                }
            nc_r025(d2.data(), src.data(), noise.data(), width, height, pitch, nmin, range);
            if (memcmp(d1.data(), d2.data(), d1.size()*4)) { fail++; printf("H fail w=%d nmin=%d range=%d\n", width, nmin, range); }
        }
        printf("Part H noise_clip r025: done\n");
    }
    // Part I: average r025 vs scalar (fork form)
    {
        const int widths[] = { 1, 3, 7, 8, 9, 15, 16, 17, 40 };
        int ifail = 0;
        for (int wi = 0; wi < 9; ++wi) {
            int width = widths[wi], height = 5, pitch = width + 2;
            std::vector<uchar4x> s0((size_t)pitch * height), s1((size_t)pitch * height);
            for (size_t i = 0; i < s0.size(); ++i) { uint8_t r1 = rnd()&0xFF, r2 = rnd()&0xFF; s0[i] = { r1,r1,r1,r1 }; s1[i] = { r2,r2,r2,r2 }; }
            std::vector<uchar4x> d1(s0.size()), d2(s0.size());
            for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x)
                for (int j = 0; j < 4; ++j)
                    ((uint8_t*)&d1[y*pitch+x])[j] = (uint8_t)((((uint8_t*)&s0[y*pitch+x])[j] + ((uint8_t*)&s1[y*pitch+x])[j]) >> 1);
            av_r025(d2.data(), s0.data(), s1.data(), width, height, pitch);
            if (memcmp(d1.data(), d2.data(), d1.size()*4)) { ifail++; fail++; printf("I fail w=%d\n", width); }
        }
        printf("Part I average r025: %s\n", ifail ? "FAIL" : "PASS");
    }
    printf(fail ? "R025 FAILED (see above)\n" : "R025 ALL PASS\n");
    return fail ? 1 : 0;
}

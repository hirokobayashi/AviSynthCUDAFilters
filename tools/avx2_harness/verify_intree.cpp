#include <cstdint>
#include <cstring>
#include <cstdio>
#include <immintrin.h>
struct uchar4x { uint8_t x, y, z, w; };
static inline int clamp255(int v) { return v<0?0:(v>255?255:v); }
struct I4 { int x, y, z, w; };
static inline I4 to_int4(uchar4x g) { return {g.x,g.y,g.z,g.w}; }
static inline I4 CalcCombe(I4 a, I4 b, I4 c, I4 d, I4 e) {
    auto v = I4{ a.x+4*c.x+e.x-3*(b.x+d.x), a.y+4*c.y+e.y-3*(b.y+d.y), a.z+4*c.z+e.z-3*(b.z+d.z), a.w+4*c.w+e.w-3*(b.w+d.w) };
    return { v.x<0?-v.x:v.x, v.y<0?-v.y:v.y, v.z<0?-v.z:v.z, v.w<0?-v.w:v.w };
}
void amt_calc_combe_avx2(uchar4x* dst, const uchar4x* src, int width, int height, int pitch) {
    // r025: 256-bit iteration (8 groups/iter, 32B/row). Two __m256i i16 halves per row
    // (16B load each, vpmovzxbw ymm converts all 16 bytes); combe math unchanged (i16);
    // abs via vpabsw (1 instr; 2 uops on SKL, 1 on ICL+); packus(t,t2)+permute4x64(0xD8)
    // packs both halves; 2x 16B stores.
    for (int y = 0; y < height; ++y) {
        const uchar4x* rm2 = src + (y - 2) * pitch;
        const uchar4x* rm1 = src + (y - 1) * pitch;
        const uchar4x* r0 = src + y * pitch;
        const uchar4x* rp1 = src + (y + 1) * pitch;
        const uchar4x* rp2 = src + (y + 2) * pitch;
        uchar4x* dr = dst + y * pitch;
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
            // r025: packus(t, t2) + permute4x64(0xD8) -> low 128 = t bytes, high 128 = t2 bytes
            __m256i pk = _mm256_packus_epi16(t, t2);
            __m256i pp = _mm256_permute4x64_epi64(pk, 0xD8);
            _mm_storeu_si128((__m128i*)((uint8_t*)dr + x * 4), _mm256_castsi256_si128(pp));
            _mm_storeu_si128((__m128i*)((uint8_t*)dr + x * 4 + 16), _mm256_extracti128_si256(pp, 1));
        }
        // scalar tail
        for (; x < width; ++x) {
            auto cb = CalcCombe(to_int4(rm2[x]), to_int4(rm1[x]), to_int4(r0[x]), to_int4(rp1[x]), to_int4(rp2[x]));
            dr[x] = uchar4x{(uint8_t)clamp255(cb.x>>2),(uint8_t)clamp255(cb.y>>2),(uint8_t)clamp255(cb.z>>2),(uint8_t)clamp255(cb.w>>2)};
        }
    }
}
int main() {
    const int widths[] = {4,5,8,12,16,17,31,32,48,64};
    for (int wi = 0; wi < 10; ++wi) for (int pat = 0; pat < 4; ++pat) {
        int width = widths[wi], height = 8, pitch = width + 4;
        uchar4x* src = new uchar4x[(size_t)pitch*(height+4)];
        uchar4x* dst = new uchar4x[(size_t)pitch*(height+4)];
        uchar4x* ref = new uchar4x[(size_t)pitch*(height+4)];
        for (size_t i = 0; i < (size_t)pitch*(height+4); ++i) {
            uint8_t v = pat==0?0:pat==1?255:pat==2?(uint8_t)((i*37)&0xFF):(uint8_t)((i*73+11)&0xFF);
            src[i] = {v,v,v,v}; dst[i] = {0,0,0,0}; ref[i] = {0,0,0,0};
        }
        amt_calc_combe_avx2(dst+2*pitch, src+2*pitch, width, height, pitch);
        for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
            auto A = to_int4((src+2*pitch)[(y-2)*pitch+x]), B = to_int4((src+2*pitch)[(y-1)*pitch+x]), C = to_int4((src+2*pitch)[y*pitch+x]), D = to_int4((src+2*pitch)[(y+1)*pitch+x]), E = to_int4((src+2*pitch)[(y+2)*pitch+x]);
            auto cb = CalcCombe(A,B,C,D,E);
            (ref+2*pitch)[y*pitch+x] = uchar4x{(uint8_t)clamp255(cb.x>>2),(uint8_t)clamp255(cb.y>>2),(uint8_t)clamp255(cb.z>>2),(uint8_t)clamp255(cb.w>>2)};
        }
        if (memcmp(dst, ref, (size_t)pitch*(height+4)*4)) { printf("MISMATCH w=%d pat=%d\n", width, pat); return 1; }
    }
    printf("IN-TREE KERNEL PASS\n");
    return 0;
}

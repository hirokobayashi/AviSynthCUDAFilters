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

// (1a) calc_combe current (r023/r024 i16, 4 groups/iter)
static void cc_cur(uchar4x* dst, const uchar4x* src, int width, int height, int pitch) {
    const __m128i v0 = _mm_setzero_si128();
    for (int y = 0; y < height; ++y) {
        const uint8_t* rm2 = (const uint8_t*)(src + (y-2)*pitch);
        const uint8_t* rm1 = (const uint8_t*)(src + (y-1)*pitch);
        const uint8_t* r0  = (const uint8_t*)(src + y*pitch);
        const uint8_t* rp1 = (const uint8_t*)(src + (y+1)*pitch);
        const uint8_t* rp2 = (const uint8_t*)(src + (y+2)*pitch);
        uint8_t* dr = (uint8_t*)(dst + y*pitch);
        int x = 0;
        for (; x + 4 <= width; x += 4) {
            __m128i a = _mm_loadu_si128((const __m128i*)(rm2 + x*4));
            __m128i b = _mm_loadu_si128((const __m128i*)(rm1 + x*4));
            __m128i c = _mm_loadu_si128((const __m128i*)(r0 + x*4));
            __m128i d = _mm_loadu_si128((const __m128i*)(rp1 + x*4));
            __m128i e = _mm_loadu_si128((const __m128i*)(rp2 + x*4));
            __m128i aL = _mm_cvtepu8_epi16(a), aH = _mm_cvtepu8_epi16(_mm_srli_si128(a, 8));
            __m128i bL = _mm_cvtepu8_epi16(b), bH = _mm_cvtepu8_epi16(_mm_srli_si128(b, 8));
            __m128i cL = _mm_cvtepu8_epi16(c), cH = _mm_cvtepu8_epi16(_mm_srli_si128(c, 8));
            __m128i dL = _mm_cvtepu8_epi16(d), dH = _mm_cvtepu8_epi16(_mm_srli_si128(d, 8));
            __m128i eL = _mm_cvtepu8_epi16(e), eH = _mm_cvtepu8_epi16(_mm_srli_si128(e, 8));
            __m128i bdL = _mm_add_epi16(bL, dL), bdH = _mm_add_epi16(bH, dH);
            __m128i cbL = _mm_sub_epi16(_mm_add_epi16(_mm_add_epi16(aL, _mm_slli_epi16(cL,2)), eL), _mm_add_epi16(bdL, _mm_slli_epi16(bdL,1)));
            __m128i cbH = _mm_sub_epi16(_mm_add_epi16(_mm_add_epi16(aH, _mm_slli_epi16(cH,2)), eH), _mm_add_epi16(bdH, _mm_slli_epi16(bdH,1)));
            __m128i sL = _mm_srai_epi16(cbL, 15), sH = _mm_srai_epi16(cbH, 15);
            __m128i absL = _mm_sub_epi16(_mm_xor_si128(cbL, sL), sL);
            __m128i absH = _mm_sub_epi16(_mm_xor_si128(cbH, sH), sH);
            _mm_storel_epi64((__m128i*)(dr + x*4), _mm_packus_epi16(_mm_srai_epi16(absL, 2), v0));
            _mm_storel_epi64((__m128i*)(dr + x*4 + 8), _mm_packus_epi16(_mm_srai_epi16(absH, 2), v0));
        }
        for (; x < width; ++x) {
            const u32g* rm2s = (const u32g*)rm2; const u32g* rm1s = (const u32g*)rm1; const u32g* r0s = (const u32g*)r0;
            const u32g* rp1s = (const u32g*)rp1; const u32g* rp2s = (const u32g*)rp2;
            I4 a = { lane(rm2s[x],0), lane(rm2s[x],1), lane(rm2s[x],2), lane(rm2s[x],3) };
            I4 b = { lane(rm1s[x],0), lane(rm1s[x],1), lane(rm1s[x],2), lane(rm1s[x],3) };
            I4 c = { lane(r0s[x],0),  lane(r0s[x],1),  lane(r0s[x],2),  lane(r0s[x],3) };
            I4 d = { lane(rp1s[x],0), lane(rp1s[x],1), lane(rp1s[x],2), lane(rp1s[x],3) };
            I4 e = { lane(rp2s[x],0), lane(rp2s[x],1), lane(rp2s[x],2), lane(rp2s[x],3) };
            I4 cb = sub4(add4(add4(a, sll4(c,2)), e), add4(sll4(add4(b,d),1), add4(b,d)));
            I4 ab = abs4(cb);
            ((u32g*)dr)[x] = g_make(clamp255(ab.x>>2), clamp255(ab.y>>2), clamp255(ab.z>>2), clamp255(ab.w>>2));
        }
    }
}

// (1b) calc_combe 256-bit variant (8 groups/iter: 2x32B loads/row, 4 cvt each ->
// 2x __m256i i16 rows, unified math, packus(t,zero)+permute4x64(0xD8), 16B store)
static void cc_256(uchar4x* dst, const uchar4x* src, int width, int height, int pitch) {
    const __m256i vzero = _mm256_setzero_si256();
    for (int y = 0; y < height; ++y) {
        const uint8_t* rm2 = (const uint8_t*)(src + (y-2)*pitch);
        const uint8_t* rm1 = (const uint8_t*)(src + (y-1)*pitch);
        const uint8_t* r0  = (const uint8_t*)(src + y*pitch);
        const uint8_t* rp1 = (const uint8_t*)(src + (y+1)*pitch);
        const uint8_t* rp2 = (const uint8_t*)(src + (y+2)*pitch);
        uint8_t* dr = (uint8_t*)(dst + y*pitch);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rm2 + x*4)));
            __m256i a2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rm2 + x*4 + 16)));
            __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rm1 + x*4)));
            __m256i b2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rm1 + x*4 + 16)));
            __m256i c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r0 + x*4)));
            __m256i c2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(r0 + x*4 + 16)));
            __m256i d = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rp1 + x*4)));
            __m256i d2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rp1 + x*4 + 16)));
            __m256i e = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rp2 + x*4)));
            __m256i e2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rp2 + x*4 + 16)));
            __m256i bd = _mm256_add_epi16(b, d), bd2 = _mm256_add_epi16(b2, d2);
            __m256i cb = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(a, _mm256_slli_epi16(c,2)), e), _mm256_add_epi16(bd, _mm256_slli_epi16(bd,1)));
            __m256i cb2 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(a2, _mm256_slli_epi16(c2,2)), e2), _mm256_add_epi16(bd2, _mm256_slli_epi16(bd2,1)));
            __m256i absr = _mm256_abs_epi16(cb);
            __m256i absr2 = _mm256_abs_epi16(cb2);
            __m256i t = _mm256_srai_epi16(absr, 2);
            __m256i t2 = _mm256_srai_epi16(absr2, 2);
            __m256i pk = _mm256_packus_epi16(t, t2);
            __m256i pp = _mm256_permute4x64_epi64(pk, 0xD8);
            _mm_storeu_si128((__m128i*)(dr + x*4), _mm256_castsi256_si128(pp));
            _mm_storeu_si128((__m128i*)(dr + x*4 + 16), _mm256_extracti128_si256(pp, 1));
        }
        for (; x < width; ++x) {
            const u32g* rm2s = (const u32g*)rm2; const u32g* rm1s = (const u32g*)rm1; const u32g* r0s = (const u32g*)r0;
            const u32g* rp1s = (const u32g*)rp1; const u32g* rp2s = (const u32g*)rp2;
            I4 a = { lane(rm2s[x],0), lane(rm2s[x],1), lane(rm2s[x],2), lane(rm2s[x],3) };
            I4 b = { lane(rm1s[x],0), lane(rm1s[x],1), lane(rm1s[x],2), lane(rm1s[x],3) };
            I4 c = { lane(r0s[x],0),  lane(r0s[x],1),  lane(r0s[x],2),  lane(r0s[x],3) };
            I4 d = { lane(rp1s[x],0), lane(rp1s[x],1), lane(rp1s[x],2), lane(rp1s[x],3) };
            I4 e = { lane(rp2s[x],0), lane(rp2s[x],1), lane(rp2s[x],2), lane(rp2s[x],3) };
            I4 cb = sub4(add4(add4(a, sll4(c,2)), e), add4(sll4(add4(b,d),1), add4(b,d)));
            I4 ab = abs4(cb);
            ((u32g*)dr)[x] = g_make(clamp255(ab.x>>2), clamp255(ab.y>>2), clamp255(ab.z>>2), clamp255(ab.w>>2));
        }
    }
}

// (2) noise_clip pack unification: packus(lim_lo, lim_hi) + permute4x64(0xD8)
//     -> low 128 = lim_lo bytes, high 128 = lim_hi bytes (both in one op pair)
static inline __m256i lim_make(uint16_t v) { return _mm256_set1_epi16((short)v); }
static void pack_cur2(__m256i lim_lo, __m256i lim_hi, __m128i* flo, __m128i* fhi) {
    __m256i pklo = _mm256_packus_epi16(lim_lo, _mm256_setzero_si256());
    *flo = _mm256_castsi256_si128(_mm256_permute4x64_epi64(pklo, 0xD8));
    __m256i pkhi = _mm256_packus_epi16(lim_hi, _mm256_setzero_si256());
    *fhi = _mm256_castsi256_si128(_mm256_permute4x64_epi64(pkhi, 0xD8));
}
static void pack_new2(__m256i lim_lo, __m256i lim_hi, __m128i* flo, __m128i* fhi) {
    __m256i pk = _mm256_packus_epi16(lim_lo, lim_hi);
    __m256i pp = _mm256_permute4x64_epi64(pk, 0xD8);
    *flo = _mm256_castsi256_si128(pp);
    *fhi = _mm256_extracti128_si256(pp, 1);
}

// (3) average 4-op floor identity: avg_epu8(a,b) - ((a^b)&1) == (a&b) + ((a^b)>>1)
static inline __m256i avg_cur(__m256i a, __m256i b) {
    // r017 form: (a&b) + ((a^b)>>1) per byte (srli_epi16 needs 0x7F7F mask)
    __m256i x = _mm256_xor_si256(a, b);
    __m256i h = _mm256_and_si256(_mm256_srli_epi16(x, 1), _mm256_set1_epi8(0x7F));
    return _mm256_add_epi8(_mm256_and_si256(a, b), h);
}
static inline __m256i avg_new(__m256i a, __m256i b) {
    // review form: avg_epu8(a,b) - ((a^b)&1) = exact floor average
    return _mm256_sub_epi8(_mm256_avg_epu8(a, b), _mm256_and_si256(_mm256_xor_si256(a, b), _mm256_set1_epi8(1)));
}

int main() {
    int fail = 0;
    // ---- (1) calc_combe: exactness + bench ----
    {
        const int widths[] = { 4, 5, 8, 12, 16, 17, 31, 32, 48, 64 };
        for (int wi = 0; wi < 10; ++wi) {
            int width = widths[wi], height = 12, pitch = width + 4;
            for (int pat = 0; pat < 4; ++pat) {
                std::vector<uchar4x> src((size_t)pitch * (height + 4));
                for (size_t i = 0; i < src.size(); ++i) {
                    uint8_t r = (pat == 0) ? 0 : (pat == 1) ? 255 : (pat == 3) ? (uint8_t)((i*37)&0xFF) : (uint8_t)(rnd()&0xFF);
                    src[i] = { r, r, r, r };
                }
                std::vector<uchar4x> d0(src.size()), d1(src.size()), d2(src.size());
                cc_scalar(d0.data() + 2*pitch, src.data() + 2*pitch, width, height, pitch);
                cc_cur(d1.data() + 2*pitch, src.data() + 2*pitch, width, height, pitch);
                cc_256(d2.data() + 2*pitch, src.data() + 2*pitch, width, height, pitch);
                if (memcmp(d0.data(), d1.data(), d0.size()*4)) { fail++; printf("cur  mismatch w=%d pat=%d\n", width, pat); }
                if (memcmp(d0.data(), d2.data(), d0.size()*4)) {
                    fail++;
                    for (size_t i = 0; i < d0.size(); ++i)
                        if (memcmp(&d0[i], &d2[i], 4)) {
                            printf("256 D w=%d p=%d grp=%zu y=%zu ref=%08x got=%08x\n",
                                width, pat, i, i / pitch, ((u32g*)d0.data())[i], ((u32g*)d2.data())[i]);
                            break;
                        }
                }
            }
        }
        printf("(1) exactness: %s\n", fail ? "FAIL" : "PASS");
        // bench 1920x1080
        int W = 1920/4, H = 1080, P = W + 8;
        std::vector<uchar4x> src((size_t)P * (H + 4));
        for (auto& g : src) { uint8_t r = rnd()&0xFF; g = { r,r,r,r }; }
        std::vector<uchar4x> d1(src.size()), d2(src.size());
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double,std::milli>(b-a).count(); };
        int iters = 40;
        auto t0 = clk::now();
        for (int i = 0; i < iters; ++i) cc_cur(d1.data()+2*P, src.data()+2*P, W, H, P);
        auto t1 = clk::now();
        for (int i = 0; i < iters; ++i) cc_256(d2.data()+2*P, src.data()+2*P, W, H, P);
        auto t2 = clk::now();
        printf("(1) calc_combe 1920x1080: cur %.3f | 256bit %.3f ms  (%.2fx)\n", ms(t0,t1)/iters, ms(t1,t2)/iters, ms(t0,t1)/ms(t1,t2));
    }
    // ---- (2) pack unification exactness ----
    {
        int bad = 0;
        for (int t = 0; t < 20000; ++t) {
            uint16_t lo_[16], hi_[16];
            for (int i = 0; i < 16; ++i) { lo_[i] = (uint16_t)(rnd()&0xFFFF); hi_[i] = (uint16_t)(rnd()&0xFFFF); }
            __m256i lo, hi; memcpy(&lo, lo_, 32); memcpy(&hi, hi_, 32);
            __m128i fa, fb, ga, gb;
            pack_cur2(lo, hi, &fa, &fb);
            pack_new2(lo, hi, &ga, &gb);
            if (memcmp(&fa,&ga,16) || memcmp(&fb,&gb,16)) { bad++; if (bad<=3) printf("    pack mismatch t=%d\n", t); }
        }
        printf("(2) noise pack unification: %s (bad=%d)\n", bad ? "FAIL" : "PASS", bad);
        if (bad) fail++;
    }
    // ---- (3) average identity exactness ----
    {
        int bad = 0;
        for (int t = 0; t < 200000; ++t) {
            __m256i a, b; uint8_t ab[32], bb[32];
            for (int i = 0; i < 32; ++i) { ab[i] = rnd()&0xFF; bb[i] = rnd()&0xFF; }
            memcpy(&a, ab, 32); memcpy(&b, bb, 32);
            __m256i r0_ = avg_cur(a, b), r1_ = avg_new(a, b);
            if (memcmp(&r0_, &r1_, 32)) { bad++; if (bad<=3) { uint8_t o0[32], o1[32]; memcpy(o0,&r0_,32); memcpy(o1,&r1_,32); printf("    avg mismatch a=%d b=%d: %d vs %d\n", ab[0], bb[0], o0[0], o1[0]); } }
        }
        printf("(3) average 4-op identity: %s (bad=%d)\n", bad ? "FAIL" : "PASS", bad);
        if (bad) fail++;
    }
    printf(fail ? "SOME FAILED\n" : "ALL PASS\n");
    return fail ? 1 : 0;
}

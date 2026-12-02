// test_r034 (rewritten): punch list #3 verdict + #6 (overlapping tail).
// - remove_combe2_r034 = x-major (proven structure) + right-aligned overlapping
//   tail when width % 4 == 0 (combe block alignment); legacy tail otherwise.
// - compare_r034 = compare with right-aligned overlapping tail.
// - bench: legacy (8px+scalar tail) vs r034 (overlapping tail), 1440 (no tail)
//   and 720 (tail fires), alternating 3 rounds.
// The y-tiling register-carry variant was prototyped first and measured
// slower on fast-path-heavy data (row-strided access defeats the prefetcher,
// cache-line utilization halves); verdict recorded in AGENTS.md - NOT adopted.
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
#ifndef min
#define min(a,b) ((a)<(b)?(a):(b))
#define max(a,b) ((a)>(b)?(a):(b))
#endif
#if defined(_MSC_VER)
#define POPCNT(x) __popcnt(x)
#else
#define POPCNT(x) __builtin_popcount(x)
#endif

static inline int BinomialMergeRef(int a, int b, int c) {
    return (a + 2 * b + c + 2) >> 2;
}
static void remove_combe2_ref(uint8_t* dst, const uint8_t* src, int width, int height, int pitch,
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

// shared 32-px chunk body
static __forceinline void rc2_chunk(const uint8_t* sr, uint8_t* dr, const uchar2* crow,
    int x, int pitch, int thcombe, const __m256i v2) {
    __m128i s16v = _mm_loadu_si128((const __m128i*)(crow + (x >> 2)));
    __m128i xsv = _mm_and_si128(s16v, _mm_set1_epi16(0x00FF));
    __m128i gev = _mm_cmpgt_epi16(xsv, _mm_set1_epi16((short)(thcombe - 1)));
    __m128i m8v = _mm_packs_epi16(gev, gev);
    unsigned none = 8 - (unsigned)POPCNT((unsigned)_mm_movemask_epi8(m8v) & 0xFF);
    __m256i vb = _mm256_loadu_si256((const __m256i*)(sr + x));
    if (none == 8) { _mm256_storeu_si256((__m256i*)(dr + x), vb); return; }
    __m256i va = _mm256_loadu_si256((const __m256i*)(sr - pitch + x));
    __m256i vc = _mm256_loadu_si256((const __m256i*)(sr + pitch + x));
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
    _mm256_storeu_si256((__m256i*)(dr + x), _mm256_blendv_epi8(vb, _mm256_permute4x64_epi64(pk, 0xD8), maskv));
}

// legacy: 8-px + scalar tail
static void remove_combe2_legacy(uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src, int width, int height, int pitch,
    const uchar2* __restrict__ combe, int c_pitch, int thcombe) {
    const __m256i v2 = _mm256_set1_epi16(2);
    for (int y = 0; y < height; ++y) {
        const uint8_t* sr = src + (size_t)y * pitch;
        uint8_t* dr = dst + (size_t)y * pitch;
        const uchar2* crow = combe + (y >> 2) * c_pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) rc2_chunk(sr, dr, crow, x, pitch, thcombe, v2);
        for (; x < width; ++x) {
            int score = crow[x >> 2].x;
            dr[x] = (score >= thcombe) ? (uint8_t)BinomialMergeRef(sr[x - pitch], sr[x], sr[x + pitch]) : sr[x];
        }
    }
}

// r034: right-aligned overlapping tail (width % 4 == 0), else legacy tail
static void remove_combe2_r034(uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src, int width, int height, int pitch,
    const uchar2* __restrict__ combe, int c_pitch, int thcombe) {
    const __m256i v2 = _mm256_set1_epi16(2);
    const bool tailOK = (width % 4) == 0;
    for (int y = 0; y < height; ++y) {
        const uint8_t* sr = src + (size_t)y * pitch;
        uint8_t* dr = dst + (size_t)y * pitch;
        const uchar2* crow = combe + (y >> 2) * c_pitch;
        int x = 0;
        for (; x + 32 <= width; x += 32) rc2_chunk(sr, dr, crow, x, pitch, thcombe, v2);
        if (tailOK && (width & 31) && width >= 32) {
            rc2_chunk(sr, dr, crow, width - 32, pitch, thcombe, v2);
            x = width;
        }
        for (; x < width; ++x) {
            int score = crow[x >> 2].x;
            dr[x] = (score >= thcombe) ? (uint8_t)BinomialMergeRef(sr[x - pitch], sr[x], sr[x + pitch]) : sr[x];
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
static void compare_r034(uint8_t* dst, const uint8_t* s0, const uint8_t* s1, const uint8_t* s2,
    const uint8_t* s3, const uint8_t* s4, int nb, int height, int pitch) {
    for (int y = 0; y < height; ++y) {
        const uint8_t* r0 = s0 + (size_t)y * pitch;
        const uint8_t* r1 = s1 + (size_t)y * pitch;
        const uint8_t* r2 = s2 + (size_t)y * pitch;
        const uint8_t* r3 = s3 + (size_t)y * pitch;
        const uint8_t* r4 = s4 + (size_t)y * pitch;
        uint8_t* q = dst + (size_t)y * pitch;
        int x = 0;
        for (; x + 32 <= nb; x += 32) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(r2 + x));
            __m256i d = _mm256_loadu_si256((const __m256i*)(r3 + x));
            __m256i e = _mm256_loadu_si256((const __m256i*)(r4 + x));
            __m256i mn = _mm256_min_epu8(_mm256_min_epu8(a, b), _mm256_min_epu8(c, _mm256_min_epu8(d, e)));
            __m256i mx = _mm256_max_epu8(_mm256_max_epu8(a, b), _mm256_max_epu8(c, _mm256_max_epu8(d, e)));
            _mm256_storeu_si256((__m256i*)(q + x), _mm256_sub_epi8(mx, mn));
        }
        if ((nb & 31) && nb >= 32) {   // r034 #6: right-aligned overlapping chunk
            x = nb - 32;
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + x));
            __m256i c = _mm256_loadu_si256((const __m256i*)(r2 + x));
            __m256i d = _mm256_loadu_si256((const __m256i*)(r3 + x));
            __m256i e = _mm256_loadu_si256((const __m256i*)(r4 + x));
            __m256i mn = _mm256_min_epu8(_mm256_min_epu8(a, b), _mm256_min_epu8(c, _mm256_min_epu8(d, e)));
            __m256i mx = _mm256_max_epu8(_mm256_max_epu8(a, b), _mm256_max_epu8(c, _mm256_max_epu8(d, e)));
            _mm256_storeu_si256((__m256i*)(q + x), _mm256_sub_epi8(mx, mn));
            x = nb;  // tail consumed (mirrors fork fix)
        }
        for (; x + 8 <= nb; x += 8) {
            __m128i a = _mm_loadl_epi64((const __m128i*)(r0 + x));
            __m128i b = _mm_loadl_epi64((const __m128i*)(r1 + x));
            __m128i c = _mm_loadl_epi64((const __m128i*)(r2 + x));
            __m128i d = _mm_loadl_epi64((const __m128i*)(r3 + x));
            __m128i e = _mm_loadl_epi64((const __m128i*)(r4 + x));
            __m128i mn = _mm_min_epu8(_mm_min_epu8(a, b), _mm_min_epu8(c, _mm_min_epu8(d, e)));
            __m128i mx = _mm_max_epu8(_mm_max_epu8(a, b), _mm_max_epu8(c, _mm_max_epu8(d, e)));
            _mm_storel_epi64((__m128i*)(q + x), _mm_sub_epi8(mx, mn));
        }
        for (; x < nb; ++x) {
            uint8_t mn = (uint8_t)min(min(r0[x], r1[x]), min(r2[x], min(r3[x], r4[x])));
            uint8_t mx = (uint8_t)max(max(r0[x], r1[x]), max(r2[x], max(r3[x], r4[x])));
            q[x] = (uint8_t)(mx - mn);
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

int main() {
    // ---- Part 1: remove_combe2 r034 vs scalar ----
    const int Ws[] = { 1440, 720, 719, 718, 717, 716, 360, 359, 358, 33, 32, 31, 30, 23, 8, 9, 15, 16, 17, 31 };
    const int H = 40;
    int cases = 0, fails = 0;
    for (int th : { 90, 100, 128, 200, 255 }) {
        for (int w : Ws) {
            for (int pd : { 0, 2 }) {
                int pitch = w + 32 + pd;
                size_t FR = (size_t)pitch * (H + 4);
                uint8_t* s = al64(FR); uint8_t* d0 = al64(FR); uint8_t* d1 = al64(FR);
                for (size_t i = 0; i < FR; ++i) s[i] = (uint8_t)(rand() & 0xFF);
                memset(d0, 0xAB, FR); memset(d1, 0xAB, FR);
                int cbw = (w + 3) / 4;
                int cbp = cbw + 2;
                size_t cFR = (size_t)cbp * (H / 4 + 2) + 4;
                uchar2* cb = (uchar2*)al64(cFR * 2);
                for (size_t i = 0; i < cFR; ++i) { cb[i].x = (uint8_t)(rand() & 0xFF); cb[i].y = (uint8_t)(rand() & 0xFF); }
                const uint8_t* src = s + pitch * 2;
                remove_combe2_ref(d0 + pitch * 2, src, w, H, pitch, cb, cbp, th);
                remove_combe2_r034(d1 + pitch * 2, src, w, H, pitch, cb, cbp, th);
                for (int y = 0; y < H; ++y)
                    if (memcmp(d0 + pitch * 2 + (size_t)y * pitch, d1 + pitch * 2 + (size_t)y * pitch, w)) {
                        printf("FAIL remove th=%d w=%d pd=%d\n", th, w, pd); ++fails; break;
                    }
                ++cases;
                afree(s); afree(d0); afree(d1); afree(cb);
            }
        }
    }
    printf("Part1 remove_combe2: %d cases, %d fails\n", cases, fails);
    if (fails) return 1;

    // ---- Part 2: compare (overlapping tail) vs scalar ----
    cases = 0; fails = 0;
    const int CWs[] = { 5760, 2880, 2879, 2878, 2876, 2864, 33, 32, 31, 40, 71, 73 };
    for (int nb : CWs) {
        for (int pd : { 0, 4 }) {
            int pitch = nb + 32 + pd;
            size_t FR = (size_t)pitch * 12;
            uint8_t* bufs[5];
            for (int i = 0; i < 5; ++i) { bufs[i] = al64(FR); for (size_t j = 0; j < FR; ++j) bufs[i][j] = (uint8_t)(rand() & 0xFF); }
            uint8_t* dst0 = al64(FR); uint8_t* dst1 = al64(FR);
            compare_ref(dst0, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], nb, 10, pitch);
            compare_r034(dst1, bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], nb, 10, pitch);
            int ok = 1;
            for (int y = 0; y < 10; ++y)
                if (memcmp(dst0 + (size_t)y * pitch, dst1 + (size_t)y * pitch, nb)) { ok = 0; break; }
            if (!ok) { printf("FAIL compare nb=%d pd=%d\n", nb, pd); ++fails; }
            ++cases;
            for (int i = 0; i < 5; ++i) afree(bufs[i]);
            afree(dst0); afree(dst1);
        }
    }
    printf("Part2 compare: %d cases, %d fails\n", cases, fails);
    if (fails) return 1;

    // ---- Part 3: bench legacy vs r034 (overlapping tail) ----
    {
        const int Hb = 1080;
        const int benchW[2] = { 1440, 720 };
        for (double active : { 0.0, 0.5, 1.0 }) {
            for (int bi = 0; bi < 2; ++bi) {
                int W = benchW[bi];
                int PB = W + 64;
                size_t fr = (size_t)PB * (Hb + 4);
                uint8_t* sb = al64(fr); uint8_t* db = al64(fr);
                for (size_t i = 0; i < fr; ++i) sb[i] = (uint8_t)(rand() & 0xFF);
                int cbw2 = (W + 3) / 4, cbp2 = cbw2 + 2;
                size_t cf2 = (size_t)cbp2 * (Hb / 4 + 2) + 4;
                uchar2* cb2 = (uchar2*)al64(cf2 * 2);
                for (size_t i = 0; i < cf2; ++i) {
                    double u = (double)rand() / RAND_MAX;
                    cb2[i].x = (uint8_t)(u < active ? 255 : 10);
                    cb2[i].y = 0;
                }
                double tl = 0, tr = 0;
                for (int round = 0; round < 3; ++round) {
                    auto t0 = std::chrono::high_resolution_clock::now();
                    for (int r = 0; r < 10; ++r) remove_combe2_legacy(db, sb + PB * 2, W, Hb, PB, cb2, cbp2, 100);
                    auto t1 = std::chrono::high_resolution_clock::now();
                    for (int r = 0; r < 10; ++r) remove_combe2_r034(db, sb + PB * 2, W, Hb, PB, cb2, cbp2, 100);
                    auto t2 = std::chrono::high_resolution_clock::now();
                    tl += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    tr += std::chrono::duration<double, std::milli>(t2 - t1).count();
                }
                printf("bench W=%d active=%.2f: legacy %.3f ms | r034-tail %.3f ms (%.2fx)\n",
                    W, active, tl / 30, tr / 30, tl / tr);
                afree(sb); afree(db); afree(cb2);
            }
        }
    }
    printf("R034 ALL PASS\n");
    return 0;
}

// verify_frame_r034.cpp - AUTO-GENERATED from fork KFM sources (r034)
// Exercises the ACTUAL fork implementations (with the r034 overlapping tails)
// verify_infork_frame.cpp - include-based verification against the REAL fork TUs.
// Converted from verify_frame_r034.cpp: the embedded kernel copies were replaced
// by #include of KFM/*AVX2.cpp, so this TU always exercises the production code
// (remove_combe2 / compare / min / merge_static; NT vs storeu is auto-selected
//  by alignment inside cpu_*_avx2, so both paths are covered by the pitch sweep).
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <initializer_list>
#include "../../KFM/KFMVectorCompat.h"
bool IsAVX2Available() { return true; }
#include "../../KFM/CombingAnalyzeAVX2.cpp"
#include "../../KFM/DecombeUCFAVX2.cpp"
#include "../../KFM/KFMFilterBaseAVX2.cpp"
#include "../../KFM/MergeStaticAVX2.cpp"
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
    const int Ws[] = { 360, 359, 358, 180, 179, 178, 90, 89, 88, 8, 9, 10, 15, 16, 17, 23, 31, 32, 4, 5, 6, 7 };  // 4-7: merge scalar tail path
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
            cpu_compare_frames_avx2(d1, s0, s1, s2, s3, s4, w, H, pitch);
            int ok = 1;
            for (int y = 0; y < H; ++y) if (memcmp(d0 + (size_t)y*pitch4, d1 + (size_t)y*pitch4, nb)) { ok = 0; break; }
            if (!ok) { printf("FAIL compare w=%d pd=%d\n", w, pd); ++fails; }
            ++cases;
            if ((pitch4 & 31) == 0) {
                memset(d1, 0xAB, FR);
                cpu_compare_frames_avx2(d1, s0, s1, s2, s3, s4, w, H, pitch);
                ok = 1;
                for (int y = 0; y < H; ++y) if (memcmp(d0 + (size_t)y*pitch4, d1 + (size_t)y*pitch4, nb)) { ok = 0; break; }
                if (!ok) { printf("FAIL compare-NT w=%d pd=%d\n", w, pd); ++fails; }
                ++cases;
            }
            // min
            min_ref(d0, s0, s1, s2, nb, H, pitch4);
            cpu_min_frames_avx2(d1, s0, s1, s2, w, H, pitch);
            ok = 1;
            for (int y = 0; y < H; ++y) if (memcmp(d0 + (size_t)y*pitch4, d1 + (size_t)y*pitch4, nb)) { ok = 0; break; }
            if (!ok) { printf("FAIL min w=%d pd=%d\n", w, pd); ++fails; }
            ++cases;
            // merge
            merge_ref(d0, s3, s4, fl, nb, H, pitch4);
            cpu_merge_static_avx2(d1, s4, s3, pitch, fl, w, H);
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
            cpu_remove_combe2_avx2(d1 + pitch * 2, src, w, H, pitch, (const uint8_t*)cb, cbp, 100);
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

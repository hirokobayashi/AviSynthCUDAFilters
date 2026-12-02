#!/usr/bin/env python3
# mk_verify_frame_r032.py - generate verify_frame_r032.cpp from the fork's
# MergeStatic.cu AVX2 region (lines 19..249, the whole #if block), which now
# contains the r032 NT-templated kernels. The TU compiles the extracted region
# verbatim (with IsAVX2Available stubbed) and checks:
#   1. NT=true output == NT=false output (aligned dst/pitch)
#   2. NT=false output == scalar reference (per-kernel naive byte reference)
#   3. unaligned dst (or odd pitch) dispatches to the storeu path and still
#      produces identical output
#   4. tails (width%32 != 0 in bytes) covered by scalar tail
import re

SRC = '/home/hirokazu-kobayashi/forks/AviSynthCUDAFilters/KFM/MergeStatic.cu'
OUT = '/tmp/p1perf/verify_frame_r032.cpp'

# region: line 19 (#if) .. line 249 (#endif) inclusive -> 0-based 18..248.
# Take only through the end of amt_min_frames_avx2 dispatch (before
# amt_and_coefs_avx2, which needs float4 machinery from VectorFunctions.cuh).
# Find the dispatch end by marker, then drop the #if/#endif guard lines.
all_lines = open(SRC, 'rb').read().decode('cp932').split('\r\n')
end_marker = '// ---- AVX2 cpu_and_coefs (uchar4 only) ----'
end_idx = next(i for i, l in enumerate(all_lines) if l.startswith(end_marker))
region = '\n'.join(all_lines[19:end_idx])   # skip #if line; stop before and_coefs comment
assert 'amt_store32' in region and 'template <bool NT>' in region
assert region.count('amt_compare_frames_avx2_impl') >= 1
assert 'amt_min_frames_avx2_impl<true>' in region
assert 'static void amt_and_coefs_avx2' not in region

# the region references IsAVX2Available() and possibly other externs
hdr = '''// verify_frame_r032.cpp - AUTO-GENERATED from fork KFM/MergeStatic.cu (r032)
// NT-store A/B verification, in-tree extraction.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <immintrin.h>

struct uchar4 { uint8_t x, y, z, w; };
struct uint16_t_dummy {};
typedef uint8_t uint8_alias;
#ifndef _MSC_VER
#define __forceinline inline
#endif

static bool IsAVX2Available() { return true; }

// fork sources call unqualified min/max (nvcc provides them; plain cl and g++ do not)
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }

'''

tail = r'''
// ---------------- test harness ----------------
static uint8_t* al(size_t n) {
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

// scalar references (byte-level, mirror of the kernel formulas)
static void ref_merge(uint8_t* dst, const uint8_t* s60, const uint8_t* s30, const uint8_t* fl, int pitch, int nb, int h) {
    for (int y = 0; y < h; ++y) {
        const uint8_t* r30 = s30 + (size_t)y * pitch;
        const uint8_t* r60 = s60 + (size_t)y * pitch;
        const uint8_t* rfl = fl + (size_t)y * pitch;
        uint8_t* rd = dst + (size_t)y * pitch;
        for (int b = 0; b < nb; ++b) {
            int c = rfl[b], v30 = r30[b], v60 = r60[b];
            rd[b] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
        }
    }
}
static void ref_compare(uint8_t* dst, const uint8_t* const* s, int pitch, int nb, int h) {
    for (int y = 0; y < h; ++y)
        for (int b = 0; b < nb; ++b) {
            int mn = 255, mx = 0;
            for (int k = 0; k < 5; ++k) { int v = s[k][(size_t)y * pitch + b]; mn = std::min(mn, v); mx = std::max(mx, v); }
            dst[(size_t)y * pitch + b] = (uint8_t)(mx - mn);
        }
}
static void ref_min(uint8_t* dst, const uint8_t* const* s, int pitch, int nb, int h) {
    for (int y = 0; y < h; ++y)
        for (int b = 0; b < nb; ++b)
            dst[(size_t)y * pitch + b] = (uint8_t)std::min(std::min(s[0][(size_t)y * pitch + b], s[1][(size_t)y * pitch + b]), s[2][(size_t)y * pitch + b]);
}

int main() {
    // fork pitch is in uchar4 units: row stride = pitch*4 bytes. Widths in
    // uchar4 units sweep covers the 32px loop + 8px + scalar tails.
    const int WS[] = { 360, 359, 358, 90, 89, 23, 8, 9, 10, 15, 16, 17 };
    const int H = 12;
    int cases = 0, fails = 0;
    for (int w4 : WS) {
        const int nb = w4 * 4;              // bytes per row
        for (int pm : { 0, 32 }) {          // row pad: 0 or 32 bytes
            const int row_bytes = nb + pm;  // byte stride
            const int pitch4 = row_bytes / 4;
            size_t FR = (size_t)row_bytes * (H + 2) + 64;
            uint8_t *s0 = al(FR), *s1 = al(FR), *s2 = al(FR), *s3 = al(FR), *s4 = al(FR);
            uint8_t *fl = al(FR);
            uint8_t *dN = al(FR), *dR = al(FR), *dref = al(FR), *dM = al(FR);
            for (size_t i = 0; i < FR; ++i) {
                s0[i] = (uint8_t)(rand() & 0xFF); s1[i] = (uint8_t)(rand() & 0xFF);
                s2[i] = (uint8_t)(rand() & 0xFF); s3[i] = (uint8_t)(rand() & 0xFF);
                s4[i] = (uint8_t)(rand() & 0xFF);
                fl[i] = (uint8_t)(rand() & 0xFF);   // includes c>128 cases (wrap semantics, mirrors production scalar)
                dN[i] = dR[i] = dref[i] = dM[i] = 0xAB;
            }
            const uint8_t* s5[5] = { s0, s1, s2, s3, s4 };

            // merge: flag = s2 (values >128 exercise wrap semantics)
            // NT path (aligned dst + aligned stride) must equal storeu impl
            amt_merge_static_avx2((uchar4*)dN, (uchar4*)s1, (uchar4*)s0, pitch4, (uchar4*)s2, w4, H);
            amt_merge_static_avx2_impl<false>((uchar4*)dR, (uchar4*)s1, (uchar4*)s0, pitch4, (uchar4*)s2, w4, H);
            ref_merge(dref, s1, s0, s2, row_bytes, nb, H);
            for (int y = 0; y < H; ++y) if (memcmp(dN + (size_t)y * row_bytes, dR + (size_t)y * row_bytes, nb)) { printf("FAIL merge NTvsREG w4=%d pm=%d\n", w4, pm); ++fails; break; }
            for (int y = 0; y < H; ++y) if (memcmp(dN + (size_t)y * row_bytes, dref + (size_t)y * row_bytes, nb)) { printf("FAIL merge vs ref w4=%d pm=%d\n", w4, pm); ++fails; break; }
            if ((row_bytes & 31) == 0) {   // forced-NT only valid when stride is 32B-aligned
                amt_merge_static_avx2_impl<true>((uchar4*)dR, (uchar4*)s1, (uchar4*)s0, pitch4, (uchar4*)s2, w4, H);
                for (int y = 0; y < H; ++y) if (memcmp(dR + (size_t)y * row_bytes, dref + (size_t)y * row_bytes, nb)) { printf("FAIL merge NT vs ref w4=%d pm=%d\n", w4, pm); ++fails; break; }
            }
            // misaligned dst -> wrapper takes the storeu path, same output
            amt_merge_static_avx2((uchar4*)(dM + 8), (uchar4*)s1, (uchar4*)s0, pitch4, (uchar4*)s2, w4, H);
            for (int y = 0; y < H; ++y) if (memcmp(dM + 8 + (size_t)y * row_bytes, dref + (size_t)y * row_bytes, nb)) { printf("FAIL merge misaligned w4=%d\n", w4); ++fails; break; }
            ++cases;

            // compare
            amt_compare_frames_avx2((uchar4*)dN, (uchar4*)s0, (uchar4*)s1, (uchar4*)s2, (uchar4*)s3, (uchar4*)s4, w4, H, pitch4);
            amt_compare_frames_avx2_impl<false>((uchar4*)dR, (uchar4*)s0, (uchar4*)s1, (uchar4*)s2, (uchar4*)s3, (uchar4*)s4, w4, H, pitch4);
            if ((row_bytes & 31) == 0)
                amt_compare_frames_avx2_impl<true>((uchar4*)dR, (uchar4*)s0, (uchar4*)s1, (uchar4*)s2, (uchar4*)s3, (uchar4*)s4, w4, H, pitch4);
            ref_compare(dref, s5, row_bytes, nb, H);
            for (int y = 0; y < H; ++y) if (memcmp(dN + (size_t)y * row_bytes, dR + (size_t)y * row_bytes, nb)) { printf("FAIL compare NTvsREG w4=%d pm=%d\n", w4, pm); ++fails; break; }
            for (int y = 0; y < H; ++y) if (memcmp(dN + (size_t)y * row_bytes, dref + (size_t)y * row_bytes, nb)) { printf("FAIL compare vs ref w4=%d pm=%d\n", w4, pm); ++fails; break; }
            amt_compare_frames_avx2((uchar4*)(dM + 8), (uchar4*)s0, (uchar4*)s1, (uchar4*)s2, (uchar4*)s3, (uchar4*)s4, w4, H, pitch4);
            for (int y = 0; y < H; ++y) if (memcmp(dM + 8 + (size_t)y * row_bytes, dref + (size_t)y * row_bytes, nb)) { printf("FAIL compare misaligned w4=%d\n", w4); ++fails; break; }
            ++cases;

            // min
            amt_min_frames_avx2((uchar4*)dN, (uchar4*)s0, (uchar4*)s1, (uchar4*)s2, w4, H, pitch4);
            amt_min_frames_avx2_impl<false>((uchar4*)dR, (uchar4*)s0, (uchar4*)s1, (uchar4*)s2, w4, H, pitch4);
            if ((row_bytes & 31) == 0)
                amt_min_frames_avx2_impl<true>((uchar4*)dR, (uchar4*)s0, (uchar4*)s1, (uchar4*)s2, w4, H, pitch4);
            ref_min(dref, s5, row_bytes, nb, H);
            for (int y = 0; y < H; ++y) if (memcmp(dN + (size_t)y * row_bytes, dR + (size_t)y * row_bytes, nb)) { printf("FAIL min NTvsREG w4=%d pm=%d\n", w4, pm); ++fails; break; }
            for (int y = 0; y < H; ++y) if (memcmp(dN + (size_t)y * row_bytes, dref + (size_t)y * row_bytes, nb)) { printf("FAIL min vs ref w4=%d pm=%d\n", w4, pm); ++fails; break; }
            amt_min_frames_avx2((uchar4*)(dM + 8), (uchar4*)s0, (uchar4*)s1, (uchar4*)s2, w4, H, pitch4);
            for (int y = 0; y < H; ++y) if (memcmp(dM + 8 + (size_t)y * row_bytes, dref + (size_t)y * row_bytes, nb)) { printf("FAIL min misaligned w4=%d\n", w4); ++fails; break; }
            ++cases;

            for (uint8_t* p : { s0, s1, s2, s3, s4, fl, dN, dR, dref, dM }) afree(p);
        }
    }
    if (fails) { printf("FRAME IN-TREE FAIL (%d fails)\n", fails); return 1; }
    printf("FRAME IN-TREE PASS (%d cases: NT==storeu==scalar, misaligned fallback OK)\n", cases);
    return 0;
}
'''

open(OUT, 'w', encoding='utf-8', newline='\n').write(hdr + region + '\n' + tail)
print('generated', OUT)

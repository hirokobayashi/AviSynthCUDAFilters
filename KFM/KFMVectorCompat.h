#pragma once
// -----------------------------------------------------------------------------------------
// CUDA vector-type compatibility for the pure-C++ AVX2 translation units
// (CombingAnalyzeAVX2.cpp / DecombeUCFAVX2.cpp / KFMFilterBaseAVX2.cpp / MergeStaticAVX2.cpp).
//
// Those files cannot include CUDA headers (they are built as plain C++ with
// per-file AVX2 flags, like DeblockAVX.cpp), but the scalar tails of the
// kernels reuse the same vector arithmetic the .cu files get from
// VectorFunctions.cuh. The structs below are layout-compatible with the CUDA
// builtins; everything here is internal-linkage after inlining and must not
// be included from a translation unit compiled by nvcc.
// -----------------------------------------------------------------------------------------
#ifndef __CUDACC__

#include <stdint.h>
#include <cstdlib>
#ifdef _MSC_VER
#include <intrin.h>
#include <immintrin.h>
// nvcc's host headers define __restrict__; plain MSVC does not.
#ifndef __restrict__
#define __restrict__ __restrict
#endif
#else
#include <x86intrin.h>
#ifndef __forceinline
#define __forceinline inline
#endif
#endif

// __popcnt (MSVC intrinsic; g++/clang use the builtin)
#ifndef _MSC_VER
#ifndef __popcnt
#define __popcnt(x) __builtin_popcount(x)
#endif
#endif

struct uchar2 { uint8_t x, y; };
struct uchar4 { uint8_t x, y, z, w; };
struct int4   { int32_t x, y, z, w; };
struct float4 { float x, y, z, w; };

// int4 arithmetic (CUDA vector_functions.h equivalents, per-lane)
static __forceinline int4 operator+(int4 a, int4 b) { return int4{ a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w }; }
static __forceinline int4 operator-(int4 a, int4 b) { return int4{ a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w }; }
static __forceinline int4 operator*(int4 a, int4 b) { return int4{ a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w }; }
static __forceinline int4 operator&(int4 a, int4 b) { return int4{ a.x & b.x, a.y & b.y, a.z & b.z, a.w & b.w }; }
static __forceinline int4 operator|(int4 a, int4 b) { return int4{ a.x | b.x, a.y | b.y, a.z | b.z, a.w | b.w }; }
static __forceinline int4 operator^(int4 a, int4 b) { return int4{ a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w }; }
static __forceinline int4 operator+(int4 a, int b) { return int4{ a.x + b, a.y + b, a.z + b, a.w + b }; }
static __forceinline int4 operator-(int4 a, int b) { return int4{ a.x - b, a.y - b, a.z - b, a.w - b }; }
static __forceinline int4 operator*(int4 a, int b) { return int4{ a.x * b, a.y * b, a.z * b, a.w * b }; }
static __forceinline int4 operator<<(int4 a, int s) { return int4{ a.x << s, a.y << s, a.z << s, a.w << s }; }
static __forceinline int4 operator>>(int4 a, int s) { return int4{ a.x >> s, a.y >> s, a.z >> s, a.w >> s }; }

static __forceinline int4 abs(int4 a) { return int4{ a.x < 0 ? -a.x : a.x, a.y < 0 ? -a.y : a.y, a.z < 0 ? -a.z : a.z, a.w < 0 ? -a.w : a.w }; }
static __forceinline int4 min(int4 a, int4 b) { return int4{ a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w }; }
static __forceinline int4 max(int4 a, int4 b) { return int4{ a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w }; }
static __forceinline int4 clamp(int4 v, int lo, int hi) {
    return int4{ v.x < lo ? lo : (v.x > hi ? hi : v.x),
                 v.y < lo ? lo : (v.y > hi ? hi : v.y),
                 v.z < lo ? lo : (v.z > hi ? hi : v.z),
                 v.w < lo ? lo : (v.w > hi ? hi : v.w) };
}

static __forceinline int min(int a, int b) { return a < b ? a : b; }
static __forceinline int max(int a, int b) { return a > b ? a : b; }

// float4 arithmetic (VectorFunctions.cuh equivalents, per-lane)
static __forceinline float4 operator+(float4 a, float4 b) { return float4{ a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w }; }
static __forceinline float4 operator-(float4 a, float4 b) { return float4{ a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w }; }
static __forceinline float4 operator*(float4 a, float4 b) { return float4{ a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w }; }
static __forceinline float4 operator*(float4 a, float b) { return float4{ a.x * b, a.y * b, a.z * b, a.w * b }; }
static __forceinline float4 operator+(float4 a, float b) { return float4{ a.x + b, a.y + b, a.z + b, a.w + b }; }
static __forceinline float4 max(float4 a, float4 b) { return float4{ a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w }; }
static __forceinline float4 min(float4 a, float4 b) { return float4{ a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w }; }
static __forceinline float4 max(float4 a, float b) { return float4{ a.x > b ? a.x : b, a.y > b ? a.y : b, a.z > b ? a.z : b, a.w > b ? a.w : b }; }
static __forceinline float4 min(float4 a, float b) { return float4{ a.x < b ? a.x : b, a.y < b ? a.y : b, a.z < b ? a.z : b, a.w < b ? a.w : b }; }
static __forceinline float4 clamp(float4 v, float lo, float hi) {
    return float4{ v.x < lo ? lo : (v.x > hi ? hi : v.x),
                   v.y < lo ? lo : (v.y > hi ? hi : v.y),
                   v.z < lo ? lo : (v.z > hi ? hi : v.z),
                   v.w < lo ? lo : (v.w > hi ? hi : v.w) };
}

// to_int / to_float / VHelper (VectorFunctions.cuh equivalents, u8 domain)
static __forceinline int4 to_int(uchar4 a) { return int4{ a.x, a.y, a.z, a.w }; }
static __forceinline float4 to_float(uchar4 a) {
    return float4{ (float)a.x, (float)a.y, (float)a.z, (float)a.w };
}
template<typename T> struct VHelper { };
template<> struct VHelper<uchar4> {
    static __forceinline uchar4 cast_to(int4 a) {
        return uchar4{ (uint8_t)a.x, (uint8_t)a.y, (uint8_t)a.z, (uint8_t)a.w };
    }
    static __forceinline uchar4 cast_to(float4 a) {
        return uchar4{ (uint8_t)a.x, (uint8_t)a.y, (uint8_t)a.z, (uint8_t)a.w };
    }
};
template<> struct VHelper<float4> {
    static __forceinline uchar4 cast_to(float4 a) {
        return uchar4{ (uint8_t)a.x, (uint8_t)a.y, (uint8_t)a.z, (uint8_t)a.w };
    }
};

// CalcCombe (KFMFilterBase.cuh equivalent on int4 lanes)
static __forceinline int4 CalcCombe(int4 a, int4 b, int4 c, int4 d, int4 e) {
    return abs(a + c * 4 + e - (b + d) * 3);
}

// scalar combe helpers (CombingAnalyze.cu equivalents, u8 domain)
static __forceinline int absdiff_u8(int a, int b) { return a > b ? a - b : b - a; }
static __forceinline int calc_combe(uint8_t L0, uint8_t L1, uint8_t L2, uint8_t L3,
                                    uint8_t L4, uint8_t L5, uint8_t L6, uint8_t L7) {
    int d8 = absdiff_u8(L0, L7);
    int diffT = absdiff_u8(L0, L1) + absdiff_u8(L1, L2) + absdiff_u8(L2, L3) + absdiff_u8(L3, L4)
             + absdiff_u8(L4, L5) + absdiff_u8(L5, L6) + absdiff_u8(L6, L7) - d8;
    int diffE = absdiff_u8(L0, L2) + absdiff_u8(L2, L4) + absdiff_u8(L4, L6) + absdiff_u8(L6, L7) - d8;
    int diffO = absdiff_u8(L0, L1) + absdiff_u8(L1, L3) + absdiff_u8(L3, L5) + absdiff_u8(L5, L7) - d8;
    return diffT - diffE - diffO;
}
static __forceinline int calc_diff(uint8_t L00, uint8_t L10, uint8_t L01, uint8_t L11,
                                   uint8_t L02, uint8_t L12, uint8_t L03, uint8_t L13) {
    return absdiff_u8(L00, L10) + absdiff_u8(L01, L11) + absdiff_u8(L02, L12) + absdiff_u8(L03, L13);
}

// dev_limitter (DecombeUCF.cu host/device scalar, u8 domain)
static __forceinline int dev_limitter(int x, int nmin, int range) {
    return (x == 128)
        ? 128
        : ((x < 128)
            ? ((((127 - range) < x) & (x < (128 - nmin))) ? 0 : 56)
            : ((((128 + nmin) < x) & (x < (129 + range))) ? 255 : 199));
}

// BinomialMerge (CombingAnalyze.cu host/device)
static __forceinline int BinomialMerge(int a, int b, int c) {
    return (a + 2 * b + c + 2) >> 2;
}

// block geometry (CombingAnalyze.cu enum, DC_* names)
enum {
    DC_OVERLAP = 4,
    DC_BLOCK_SIZE = 8,
};

#endif // __CUDACC__

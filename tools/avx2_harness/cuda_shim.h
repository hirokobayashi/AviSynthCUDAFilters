// cuda_shim.h — minimal host-side CUDA vector-type shim so the r017–r022 tests
// build with plain g++ (no CUDA toolkit). Provides only what those tests use:
// uchar4/uint4/int4/float4 + make_* + the few helper functions they reference.
// MSVC builds do not include this file (real CUDA headers used there).
#pragma once
#include <cstdint>
// ---- nvcc/MSVC macro shims (host-only build) ----
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline
#define __forceinline inline
#endif
#ifndef __global__
#define __global__
#endif
#include <algorithm>   // max/min used verbatim in scalar refs
using std::max;
using std::min;


typedef unsigned char uchar;
typedef unsigned short ushort;

struct uchar4 { uchar x, y, z, w; };
struct uint4  { unsigned int x, y, z, w; };
struct int4   { int x, y, z, w; };
struct float4 { float x, y, z, w; };
struct uchar2 { uchar x, y; };

static inline uchar4 make_uchar4(uchar x, uchar y, uchar z, uchar w) { uchar4 r = { x, y, z, w }; return r; }
static inline uint4  make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { uint4 r = { x, y, z, w }; return r; }
static inline int4   make_int4(int x, int y, int z, int w) { int4 r = { x, y, z, w }; return r; }
static inline float4 make_float4(float x, float y, float z, float w) { float4 r = { x, y, z, w }; return r; }

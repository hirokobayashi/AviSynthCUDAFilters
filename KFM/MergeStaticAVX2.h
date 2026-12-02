#pragma once
// AVX2 kernels (extracted from MergeStatic.cu).
// CUDA vector types are not used in the API; planes are passed as uint8_t*.
#include <stdint.h>
bool IsAVX2Available();   // defined in Deblock.cu

void cpu_merge_static_avx2(uint8_t* dstp_, const uint8_t* src60_, const uint8_t* src30_, int pitch,
    const uint8_t* flagp_, int width, int height);

void cpu_compare_frames_avx2(uint8_t* dst_,
    const uint8_t* src0_, const uint8_t* src1_, const uint8_t* src2_, const uint8_t* src3_, const uint8_t* src4_,
    int width, int height, int pitch);

void cpu_min_frames_avx2(uint8_t* dst_,
    const uint8_t* src0_, const uint8_t* src1_, const uint8_t* src2_,
    int width, int height, int pitch);

void cpu_and_coefs_avx2(uint8_t* dstp_, const uint8_t* diffp_,
    int width, int height, int pitch, float invcombe, float invdiff);


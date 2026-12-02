#pragma once
// AVX2 kernels (extracted from DecombeUCF.cu).
// CUDA vector types are not used in the API; planes are passed as uint8_t*.
#include <stdint.h>
bool IsAVX2Available();   // defined in Deblock.cu

void cpu_noise_clip_avx2(uint8_t* dst_, const uint8_t* src_, const uint8_t* noise_,
    int width, int height, int pitch, int nmin, int range);

void cpu_analyze_noise_avx2(uint64_t* result,
    const uint8_t* src0_, const uint8_t* src1_, const uint8_t* src2_,
    int width, int height, int pitch);

void cpu_analyze_diff_avx2(
    uint64_t* result, const uint8_t* f0_, const uint8_t* f1_,
    int width, int height, int pitch);


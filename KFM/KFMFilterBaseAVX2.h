#pragma once
// AVX2 kernels (extracted from KFMFilterBase.cu).
// CUDA vector types are not used in the API; planes are passed as uint8_t*.
#include <stdint.h>
bool IsAVX2Available();   // defined in Deblock.cu

void cpu_average_avx2(uint8_t* dst_, const uint8_t* src0_, const uint8_t* src1_, int width, int height, int pitch);

void cpu_calc_combe_avx2(uint8_t* dst_, const uint8_t* src_, int width, int height, int pitch);

void cpu_extend_coef_avx2(uint8_t* dst_, const uint8_t* src_, int width, int height, int pitch);

void cpu_merge_uvcoefs_avx2(uint8_t* fY,
    const uint8_t* fU, const uint8_t* fV,
    int width, int height, int pitchY, int pitchUV);

void cpu_apply_uvcoefs_420_avx2(
    const uint8_t* fY, uint8_t* fU, uint8_t* fV,
    int widthUV, int heightUV, int pitchY, int pitchUV);


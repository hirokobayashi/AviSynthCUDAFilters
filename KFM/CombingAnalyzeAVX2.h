#pragma once
// AVX2 kernels (extracted from CombingAnalyze.cu).
// CUDA vector types are not used in the API; planes are passed as uint8_t*.
#include <stdint.h>
#ifdef _MSC_VER
#ifndef __restrict__
#define __restrict__ __restrict
#endif
#endif
bool IsAVX2Available();   // defined in Deblock.cu

template<bool PARITY>
void cpu_analyze_frame_avx2(uint8_t* flag_, int fpitch,
    const uint8_t* f0, const uint8_t* f1, int pitch, int nBlkX, int nBlkY, int shift);

void cpu_clean_super_avx2(uint8_t* dst_,
    const uint8_t* prev_, const uint8_t* cur_,
    int width, int height, int pitch, int thresh);

void cpu_remove_combe2_avx2(uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src, int width, int height, int pitch,
    const uint8_t* combe_, int c_pitch, int thcombe);


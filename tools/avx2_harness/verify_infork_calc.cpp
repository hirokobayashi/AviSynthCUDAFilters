#include <cstdint>
#include <cstring>
#include <cstdio>
#include <immintrin.h>
#include "../../KFM/KFMVectorCompat.h"
bool IsAVX2Available() { return true; }
#include "../../KFM/CombingAnalyzeAVX2.cpp"
#include "../../KFM/DecombeUCFAVX2.cpp"
#include "../../KFM/KFMFilterBaseAVX2.cpp"
#include "../../KFM/MergeStaticAVX2.cpp"
struct uchar4x { uint8_t x, y, z, w; };
static inline int clamp255_l(int v) { return v<0?0:(v>255?255:v); }
struct I4 { int x, y, z, w; };
static inline I4 to_int4(uchar4x g) { return {g.x,g.y,g.z,g.w}; }
static inline I4 CalcCombe(I4 a, I4 b, I4 c, I4 d, I4 e) {
    auto v = I4{ a.x+4*c.x+e.x-3*(b.x+d.x), a.y+4*c.y+e.y-3*(b.y+d.y), a.z+4*c.z+e.z-3*(b.z+d.z), a.w+4*c.w+e.w-3*(b.w+d.w) };
    return { v.x<0?-v.x:v.x, v.y<0?-v.y:v.y, v.z<0?-v.z:v.z, v.w<0?-v.w:v.w };
}
int main() {
    const int widths[] = {4,5,8,12,16,17,31,32,48,64};
    for (int wi = 0; wi < 10; ++wi) for (int pat = 0; pat < 4; ++pat) {
        int width = widths[wi], height = 8, pitch = width + 4;
        uchar4x* src = new uchar4x[(size_t)pitch*(height+4)];
        uchar4x* dst = new uchar4x[(size_t)pitch*(height+4)];
        uchar4x* ref = new uchar4x[(size_t)pitch*(height+4)];
        for (size_t i = 0; i < (size_t)pitch*(height+4); ++i) {
            uint8_t v = pat==0?0:pat==1?255:pat==2?(uint8_t)((i*37)&0xFF):(uint8_t)((i*73+11)&0xFF);
            src[i] = {v,v,v,v}; dst[i] = {0,0,0,0}; ref[i] = {0,0,0,0};
        }
        cpu_calc_combe_avx2((uint8_t*)(dst+2*pitch), (const uint8_t*)(src+2*pitch), width, height, pitch);
        for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
            auto A = to_int4((src+2*pitch)[(y-2)*pitch+x]), B = to_int4((src+2*pitch)[(y-1)*pitch+x]), C = to_int4((src+2*pitch)[y*pitch+x]), D = to_int4((src+2*pitch)[(y+1)*pitch+x]), E = to_int4((src+2*pitch)[(y+2)*pitch+x]);
            auto cb = CalcCombe(A,B,C,D,E);
            (ref+2*pitch)[y*pitch+x] = uchar4x{(uint8_t)clamp255_l(cb.x>>2),(uint8_t)clamp255_l(cb.y>>2),(uint8_t)clamp255_l(cb.z>>2),(uint8_t)clamp255_l(cb.w>>2)};
        }
        if (memcmp(dst, ref, (size_t)pitch*(height+4)*4)) { printf("MISMATCH w=%d pat=%d\n", width, pat); return 1; }
    }
    printf("IN-TREE KERNEL PASS\n");
    return 0;
}

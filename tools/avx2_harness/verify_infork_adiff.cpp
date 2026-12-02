#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <vector>
#include "../../KFM/KFMVectorCompat.h"
bool IsAVX2Available() { return true; }
#include "../../KFM/CombingAnalyzeAVX2.cpp"
#include "../../KFM/DecombeUCFAVX2.cpp"
#include "../../KFM/KFMFilterBaseAVX2.cpp"
#include "../../KFM/MergeStaticAVX2.cpp"
struct uchar4x { uint8_t x, y, z, w; };
int main() {
    const int widths[] = {1, 3, 5, 8, 9, 16, 21, 40};
    int bad = 0, cases = 0;
    srand(1234);
    for (int wi = 0; wi < 8; ++wi) for (int hi = 0; hi < 3; ++hi) {
        int width = widths[wi], height = 5 + hi, pitch = width + 3;
        std::vector<uchar4x> f0((size_t)pitch * (height + 4)), f1((size_t)pitch * (height + 4));
        for (size_t i = 0; i < f0.size(); ++i) { uint8_t r1 = rand() & 0xFF, r2 = rand() & 0xFF; f0[i] = {r1,r1,r1,r1}; f1[i] = {r2,r2,r2,r2}; }
        uint64_t ref[2] = {0,0}, got[2] = {0,0};
        for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) for (int j = 0; j < 4; ++j) {
            int A = ((uint8_t*)&f0[(y-2+2)*pitch+x])[j], B = ((uint8_t*)&f0[(y-1+2)*pitch+x])[j], C = ((uint8_t*)&f0[(y+2)*pitch+x])[j], D = ((uint8_t*)&f0[(y+1+2)*pitch+x])[j], E = ((uint8_t*)&f0[(y+2+2)*pitch+x])[j];
            int cb = A + 4*C + E - 3*(B+D); ref[0] += (uint64_t)(cb < 0 ? -cb : cb);
            const uchar4x* q0 = ((y&1) ? &f0[(y-2+2)*pitch+x] : &f1[(y-2+2)*pitch+x]);
            const uchar4x* q1 = ((y&1) ? &f1[(y-1+2)*pitch+x] : &f0[(y-1+2)*pitch+x]);
            const uchar4x* q2 = ((y&1) ? &f0[(y+2)*pitch+x] : &f1[(y+2)*pitch+x]);
            const uchar4x* q3 = ((y&1) ? &f1[(y+1+2)*pitch+x] : &f0[(y+1+2)*pitch+x]);
            const uchar4x* q4 = ((y&1) ? &f0[(y+2+2)*pitch+x] : &f1[(y+2+2)*pitch+x]);
            int A2 = ((uint8_t*)q0)[j], B2 = ((uint8_t*)q1)[j], C2 = ((uint8_t*)q2)[j], D2 = ((uint8_t*)q3)[j], E2 = ((uint8_t*)q4)[j];
            int cb2 = A2 + 4*C2 + E2 - 3*(B2+D2); ref[1] += (uint64_t)(cb2 < 0 ? -cb2 : cb2);
        }
        cpu_analyze_diff_avx2(got, (const uint8_t*)(f0.data() + 2*pitch), (const uint8_t*)(f1.data() + 2*pitch), width, height, pitch);
        if (ref[0] != got[0] || ref[1] != got[1]) { bad++; printf("adiff fail w=%d h=%d: %llu/%llu vs %llu/%llu\n", width, height, (unsigned long long)ref[0], (unsigned long long)ref[1], (unsigned long long)got[0], (unsigned long long)got[1]); }
        cases++;
    }
    printf(bad ? "ADIFF IN-TREE FAIL (%d cases)\n" : "ADIFF IN-TREE PASS (%d cases)\n", cases);
    return bad ? 1 : 0;
}

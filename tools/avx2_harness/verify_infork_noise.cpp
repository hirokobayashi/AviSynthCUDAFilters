#include <cstdint>
#include <cstdio>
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
    const int widths[] = {1, 3, 5, 9, 16, 40, 90};
    int bad = 0, cases = 0;
    for (int wi = 0; wi < 7; ++wi) for (int hi = 0; hi < 3; ++hi) {
        int width = widths[wi], height = 5 + hi, pitch = width + 3;
        std::vector<uchar4x> s0((size_t)pitch * (height + 4)), s1((size_t)pitch * (height + 4)), s2((size_t)pitch * (height + 4));
        for (size_t i = 0; i < s0.size(); ++i) { uint8_t a = rand() & 0xFF, b = rand() & 0xFF, c = rand() & 0xFF; s0[i] = {a,a,a,a}; s1[i] = {b,b,b,b}; s2[i] = {c,c,c,c}; }
        uint64_t ref[4] = {0,0,0,0}, got[4] = {0,0,0,0};
        for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
            uint64_t q0 = ((uint64_t*)&s0.data()[2*pitch])[0]; (void)q0;
            int s0v = 0, s1v = 0, sR0 = 0, sR1 = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t b0 = ((uint8_t*)&s0.data()[(size_t)(y+2)*pitch + x])[j];
                uint8_t b1 = ((uint8_t*)&s1.data()[(size_t)(y+2)*pitch + x])[j];
                uint8_t b2 = ((uint8_t*)&s2.data()[(size_t)(y+2)*pitch + x])[j];
                s0v += abs((int)b0 - 128); s1v += abs((int)b1 - 128);
                sR0 += abs((int)b1 - (int)b0); sR1 += abs((int)b2 - (int)b1);
            }
            ref[0] += s0v; ref[1] += s1v; ref[2] += sR0; ref[3] += sR1;
        }
        cpu_analyze_noise_avx2(got, (const uint8_t*)(s0.data() + 2*pitch), (const uint8_t*)(s1.data() + 2*pitch), (const uint8_t*)(s2.data() + 2*pitch), width, height, pitch);
        if (ref[0] != got[0] || ref[1] != got[1] || ref[2] != got[2] || ref[3] != got[3]) {
            bad++;
            printf("noise w=%d h=%d: %llu %llu %llu %llu vs %llu %llu %llu %llu\n", width, height,
                (unsigned long long)ref[0], (unsigned long long)ref[1], (unsigned long long)ref[2], (unsigned long long)ref[3],
                (unsigned long long)got[0], (unsigned long long)got[1], (unsigned long long)got[2], (unsigned long long)got[3]);
        }
        cases++;
    }
    printf(bad ? "NOISE IN-TREE FAIL (%d cases)\n" : "NOISE IN-TREE PASS (%d cases)\n", cases);
    return bad ? 1 : 0;
}

d = open('/home/hirokazu-kobayashi/forks/AviSynthCUDAFilters/KFM/CombingAnalyze.cu', 'rb').read().decode('cp932')

def grab(text, start_marker, end_marker):
    i = text.find(start_marker)
    assert i >= 0, start_marker[:50]
    j = text.find(end_marker, i + len(start_marker))
    assert j >= 0, end_marker[:50]
    return text[i:j + len(end_marker)]

kernel = grab(d, 'void amt_remove_combe2_avx2(', '\n}')
kernel = kernel.replace('__popcnt(', 'POPCNT(')
assert 'packus(s_lo, s_hi)' in kernel, 'packus marker missing'
kernel = 'static ' + kernel.replace('__restrict__ ', '')

tu = '''#include <cstdint>
#if defined(_MSC_VER)
#define POPCNT(x) __popcnt(x)
#else
#include <x86intrin.h>
#define POPCNT(x) __builtin_popcount(x)
#define __forceinline inline
#endif
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <vector>
struct uchar2x { uint8_t x, y; };
#define __forceinline inline
static inline int POPCNT32(unsigned x) { return __builtin_popcount(x); }
static inline int BinomialMerge(int a, int b, int c) { return (a + 2 * b + c + 2) >> 2; }
''' + kernel.replace('uchar2', 'uchar2x') + '''
int main() {
    const int widths[] = {1, 15, 31, 32, 33, 64, 100};
    int bad = 0, cases = 0;
    srand(777);
    for (int wi = 0; wi < 7; ++wi) for (int th = 0; th < 3; ++th) {
        int width = widths[wi], height = 12, pitch = width + 5;
        int c_pitch = width / 4 + 2;
        std::vector<uint8_t> src((size_t)pitch * (height + 2));
        std::vector<uchar2x> combe2((size_t)c_pitch * (height / 4 + 2));
        for (size_t i = 0; i < src.size(); ++i) src[i] = rand() & 0xFF;
        for (size_t i = 0; i < combe2.size(); ++i) combe2[i] = uchar2x{ (uint8_t)(rand() & 0xFF), (uint8_t)(rand() & 0xFF) };
        int thcombe = th == 0 ? 10 : th == 1 ? 100 : 200;
        std::vector<uint8_t> d1(src.size()), d2(src.size());
        for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
            int score = combe2[(x >> 2) + (y >> 2) * c_pitch].x;
            d1[x + y * pitch] = (score >= thcombe) ? (uint8_t)BinomialMerge(src[x + (y - 1) * pitch], src[x + y * pitch], src[x + (y + 1) * pitch]) : src[x + y * pitch];
        }
        amt_remove_combe2_avx2(d2.data() + pitch, src.data() + pitch, width, height, pitch, combe2.data(), c_pitch, thcombe);
        if (memcmp(d1.data(), d2.data(), d1.size())) {
            bad++;
            for (size_t i = 0; i < d1.size(); ++i) if (d1[i] != d2[i]) { printf("rc2 D w=%d th=%d at %zu (x=%zu y=%zu): ref=%d got=%d\\n", width, thcombe, i, i % (size_t)pitch, i / (size_t)pitch, d1[i], d2[i]); break; }
        }
        cases++;
    }
    printf(bad ? "RC2 IN-TREE FAIL (%d cases)\\n" : "RC2 IN-TREE PASS (%d cases)\\n", cases);
    return bad ? 1 : 0;
}
'''
open('/tmp/p1perf/verify_rc2_r027.cpp', 'w').write(tu)
print('verify_rc2_r027.cpp written', len(tu))

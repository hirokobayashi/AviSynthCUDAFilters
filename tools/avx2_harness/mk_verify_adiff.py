import re

d = open('/home/hirokazu-kobayashi/forks/AviSynthCUDAFilters/KFM/DecombeUCF.cu', 'rb').read().decode('cp932')

def grab(text, start_marker, end_marker):
    i = text.find(start_marker)
    assert i >= 0, start_marker[:50]
    j = text.find(end_marker, i + len(start_marker))
    assert j >= 0, end_marker[:50]
    return text[i:j + len(end_marker)]

helpers = ''
m = re.search(r'static __forceinline __m256i amt_to_int_m256\(const uchar4\* two\) \{.*?\n\}', d, re.S)
helpers += m.group(0) + '\n'
m = re.search(r'static __forceinline __m256i amt_combe256\(__m256i va, __m256i vb, __m256i vc, __m256i vd, __m256i ve\) \{.*?\n\}', d, re.S)
helpers += m.group(0) + '\n'
m = re.search(r'static __forceinline long long amt_hsum256\(__m256i v\) \{.*?\n\}', d, re.S)
helpers += m.group(0) + '\n'
m = re.search(r'static __forceinline __m128i amt_to_int_m\(uchar4 a\) \{.*?\n\}', d, re.S)
helpers += m.group(0) + '\n'
m = re.search(r'static __forceinline __m128i amt_combe128\(__m128i va, __m128i vb, __m128i vc, __m128i vd, __m128i ve\) \{.*?\n\}', d, re.S)
helpers += m.group(0) + '\n'
m = re.search(r'static __forceinline int amt_hsum128\(__m128i v\) \{.*?\n\}', d, re.S)
helpers += m.group(0) + '\n'

kernel = grab(d, 'static void amt_analyze_diff_avx2(', '\n}')
assert 'dedup-widen between' in kernel, 'dedup-widen marker missing in extracted kernel'

tu = '#include <cstdint>\n#include <cstdio>\n#include <cstring>\n#include <cstdlib>\n#include <immintrin.h>\n#include <vector>\nstruct uchar4x { uint8_t x, y, z, w; };\n' + '#ifndef _MSC_VER\n#define __forceinline inline\n#endif\n'
tu += helpers.replace('uchar4', 'uchar4x')
tu += kernel.replace('uchar4', 'uchar4x')
tu += '''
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
        amt_analyze_diff_avx2(got, f0.data() + 2*pitch, f1.data() + 2*pitch, width, height, pitch);
        if (ref[0] != got[0] || ref[1] != got[1]) { bad++; printf("adiff fail w=%d h=%d: %llu/%llu vs %llu/%llu\\n", width, height, (unsigned long long)ref[0], (unsigned long long)ref[1], (unsigned long long)got[0], (unsigned long long)got[1]); }
        cases++;
    }
    printf(bad ? "ADIFF IN-TREE FAIL (%d cases)\\n" : "ADIFF IN-TREE PASS (%d cases)\\n", cases);
    return bad ? 1 : 0;
}
'''
open('/tmp/p1perf/verify_adiff_r027.cpp', 'w').write(tu)
print('verify_adiff_r027.cpp written', len(tu))

d = open('/home/hirokazu-kobayashi/forks/AviSynthCUDAFilters/KFM/MergeStatic.cu', 'rb').read().decode('cp932').replace('\r\n', '\n')

def grab(text, start_marker, end_marker):
    i = text.find(start_marker)
    assert i >= 0, start_marker[:60]
    j = text.find(end_marker, i + len(start_marker))
    assert j >= 0, end_marker[:60]
    return text[i:j + len(end_marker)]

kernel = grab(d, '// i16 direct form', '\n}')
# f7/f18: clamp removed; modular-lane low-byte truncate form now expected
assert 'min_epu16' not in kernel and 'and_si256' in kernel and 'permute4x64_epi64' in kernel
kernel = kernel[kernel.find('template <bool NT>'):]
# also extract the NT-store helper and the alignment dispatcher the impl needs
store32 = grab(d, 'template <bool NT> static __forceinline void amt_store32', '\n}\n')
disp = grab(d, 'static void amt_merge_static_avx2(', '\n}\n')
kernel = store32 + '\n' + kernel + '\n' + disp

tu = '''#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <vector>
struct uchar4x { uint8_t x, y, z, w; };
#define __forceinline inline
''' + kernel.replace('uchar4', 'uchar4x') + '''
static void merge_static_ref(uint8_t* dst, const uint8_t* s60, const uint8_t* s30, const uint8_t* fl,
    int width, int height, int pitch) {
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        int c = fl[x + (size_t)y * pitch], v30 = s30[x + (size_t)y * pitch], v60 = s60[x + (size_t)y * pitch];
        dst[x + (size_t)y * pitch] = (uint8_t)((c * v30 + (128 - c) * v60 + 64) >> 7);
    }
}
int main() {
    const int widths[] = { 1, 3, 5, 9, 16, 33, 64, 100, 360 };
    const int ccaps[] = { 100, 128, 255 };   // f7: cover user-supplied flag bytes > 128
    int bad = 0, cases = 0;
    for (int wi = 0; wi < 9; ++wi) for (int cmax = 0; cmax < 3; ++cmax) {
        int width = widths[wi], height = 7, pitchb = (width * 4 + 7 + 3) & ~3;   // byte pitch, 4-aligned
        std::vector<uint8_t> s60((size_t)pitchb * height), s30((size_t)pitchb * height), fl((size_t)pitchb * height), d1((size_t)pitchb * height), d2((size_t)pitchb * height);
        int ccap = ccaps[cmax];
        for (size_t i = 0; i < s60.size(); ++i) { s60[i] = rand() & 0xFF; s30[i] = rand() & 0xFF; fl[i] = rand() % (ccap + 1); }
        // fork signature: width/pitch in uchar4 units, nb = width*4 bytes
        merge_static_ref(d1.data(), s60.data(), s30.data(), fl.data(), width * 4, height, pitchb);
        amt_merge_static_avx2((uchar4x*)d2.data(), (const uchar4x*)s60.data(), (const uchar4x*)s30.data(), pitchb >> 2, (const uchar4x*)fl.data(), width, height);
        if (memcmp(d1.data(), d2.data(), d1.size())) {
            bad++;
            for (size_t i = 0; i < d1.size(); ++i) if (d1[i] != d2[i]) { printf("merge D w=%d cmax=%d at %zu: ref=%d got=%d\\n", width, ccap, i, d1[i], d2[i]); break; }
        }
        cases++;
    }
    printf(bad ? "MERGE IN-TREE FAIL (%d cases)\\n" : "MERGE IN-TREE PASS (%d cases)\\n", cases);
    return bad ? 1 : 0;
}
'''
open('/tmp/p1perf/verify_merge_r029.cpp', 'w').write(tu)
print('verify_merge_r029.cpp written', len(tu))

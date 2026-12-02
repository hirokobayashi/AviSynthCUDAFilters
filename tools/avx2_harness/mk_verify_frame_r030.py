# r030 version of the in-tree verification TU generator.
# Differences from mk_verify_frame.py (r029): amt_lane32 was removed by r030,
# amt_store_band8 is grabbed instead; kernel header marker unchanged.
d = open('/home/hirokazu-kobayashi/forks/AviSynthCUDAFilters/KFM/CombingAnalyze.cu', 'rb').read().decode('cp932')

def grab(text, start_marker, end_marker):
    i = text.find(start_marker)
    assert i >= 0, start_marker[:60]
    j = text.find(end_marker, i + len(start_marker))
    assert j >= 0, end_marker[:60]
    return text[i:j + len(end_marker)]

# helpers from the fork (verbatim): DC_OVERLAP assumed 4
helpers = '''template<typename T> static T clamp(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }
template<typename T> static int absdiff(T a, T b) { return (int)(a > b ? a - b : b - a); }
#define __host__
#define __device__
'''
helpers += grab(d, 'template <typename pixel_t>\r\n__host__ __device__ int calc_combe(', '\n}')
helpers += '\r\n' + grab(d, 'template <typename pixel_t>\r\n__host__ __device__ int calc_diff(', '\n}')
helpers += '\n' + grab(d, 'static __forceinline __m256i amt_combe32_sad(', '\n}')
helpers += '\n' + grab(d, 'static __forceinline __m256i amt_diff32_sad(', '\n}')
helpers += '\n' + grab(d, 'static __forceinline uint8_t amt_clamp255(', '\n')   # one-liner: stop at end of line
helpers += '\n' + grab(d, 'template<bool PARITY>\r\nstatic __forceinline void amt_store_band8(', '\n}')
helpers += '\n' + grab(d, 'static __forceinline void amt_store_block(', '\n}')
helpers += '\n' + grab(d, 'static void amt_block_scalar(', '\n}')
# clamp255 used by amt_store_block lives in CommonFunctions; provide a local copy
kernel = grab(d, '// single-pass unified analyze', '\n}')
assert 'template<bool PARITY>' in kernel
assert 'cvtsi32_si128' in kernel   # the 4B last-iteration load must be present
assert 'amt_store_band8' in kernel and 'zeroupper' in kernel   # r030 epilogue present

# scalar reference: cpu_analyze_frame body (verbatim from the fork, non-AVX2 path)
scalar = grab(d, 'template<typename pixel_t, bool parity>', '\n}')
# it contains the AVX2 dispatch block; strip it for the reference
import re
scalar_ref = re.sub(r'#if ENABLE_X86_SIMD.*?#endif\r?\n', '', scalar, flags=re.S)
assert 'IsAVX2Available' not in scalar_ref, 'dispatch strip failed'
assert 'cpu_analyze_frame' in scalar_ref
# __restrict__ is a GNU extension; MSVC spells it __restrict
scalar_ref = scalar_ref.replace('__restrict__', '__restrict')

tu = '''#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <vector>
#include <type_traits>
struct uchar2x { uint8_t x, y; };
#define __forceinline inline
#define DC_OVERLAP 4
#define DC_BLOCK_SIZE 8
''' + helpers.replace('uchar2', 'uchar2x') + '''
''' + kernel.replace('uchar2', 'uchar2x') + '''
// ---- scalar reference (verbatim cpu_analyze_frame non-AVX2 body) ----
''' + scalar_ref.replace('uchar2', 'uchar2x').replace('cpu_analyze_frame', 'cpu_analyze_frame_ref') + '''
int main() {
    const int nBlkXs[] = { 8, 9, 10, 15, 16, 17, 23, 31, 40 };
    int bad = 0, cases = 0;
    for (int ni = 0; ni < 9; ++ni) for (int par = 0; par < 2; ++par) for (int sh = 0; sh < 2; ++sh) {
        int nBlkX = nBlkXs[ni], nBlkY = 7, shift = sh;
        int W = (nBlkX * 4 + 16), H = nBlkY * 4 + 16, pitch = W + 13;
        std::vector<uint8_t> f0((size_t)pitch * H), f1((size_t)pitch * H);
        for (size_t i = 0; i < f0.size(); ++i) { f0[i] = (uint8_t)(rand() & 0xFF); f1[i] = (uint8_t)(rand() & 0xFF); }
        int fpitch = nBlkX + 2;   // uchar2 units (fork convention)
        std::vector<uint8_t> g1((size_t)fpitch * 2 * (nBlkY * 2 + 2)), g2(g1.size());
        const uint8_t* s0 = f0.data() + 8 * pitch + 8, * s1 = f1.data() + 8 * pitch + 8;
        if (par) { cpu_analyze_frame_ref<unsigned char, true>((uchar2x*)g1.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); amt_analyze_frame_avx2<true>((uchar2x*)g2.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); }
        else     { cpu_analyze_frame_ref<unsigned char, false>((uchar2x*)g1.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); amt_analyze_frame_avx2<false>((uchar2x*)g2.data(), fpitch, s0, s1, pitch, nBlkX, nBlkY, shift); }
        if (memcmp(g1.data(), g2.data(), g1.size())) {
            bad++;
            for (size_t i = 0; i < g1.size(); ++i) if (g1[i] != g2[i]) { printf("frame D nBlkX=%d par=%d sh=%d at %zu: ref=%d got=%d\\n", nBlkX, par, sh, i, g1[i], g2[i]); break; }
        }
        cases++;
    }
    printf(bad ? "FRAME IN-TREE FAIL (%d cases)\\n" : "FRAME IN-TREE PASS (%d cases)\\n", cases);
    return bad ? 1 : 0;
}
'''
open('/tmp/p1perf/verify_frame_r030.cpp', 'w').write(tu)
print('verify_frame_r030.cpp written', len(tu))

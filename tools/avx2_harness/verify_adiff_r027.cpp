#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <vector>
struct uchar4x { uint8_t x, y, z, w; };
#define __forceinline inline
static __forceinline __m256i amt_to_int_m256(const uchar4x* two) {   // 2 groups = 8px
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)two));
}
static __forceinline __m256i amt_combe256(__m256i va, __m256i vb, __m256i vc, __m256i vd, __m256i ve) {
    __m256i t  = _mm256_add_epi32(va, _mm256_slli_epi32(vc, 2));
    t = _mm256_add_epi32(t, ve);
    __m256i bd = _mm256_add_epi32(vb, vd);
    t = _mm256_sub_epi32(t, _mm256_slli_epi32(bd, 1));
    t = _mm256_sub_epi32(t, bd);
    __m256i m  = _mm256_srai_epi32(t, 31);
    return _mm256_sub_epi32(_mm256_xor_si256(t, m), m);
}
static __forceinline long long amt_hsum256(__m256i v) {
    __m128i s  = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    __m128i sh = _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2));
    __m128i p  = _mm_add_epi32(s, sh);
    __m128i q  = _mm_shuffle_epi32(p, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(p, q));
}
static __forceinline __m128i amt_to_int_m(uchar4x a) {
    return _mm_cvtepu8_epi32(_mm_cvtsi32_si128(*(const int*)&a));
}
static __forceinline __m128i amt_combe128(__m128i va, __m128i vb, __m128i vc, __m128i vd, __m128i ve) {
    __m128i t  = _mm_add_epi32(va, _mm_slli_epi32(vc, 2));
    t = _mm_add_epi32(t, ve);
    __m128i bd = _mm_add_epi32(vb, vd);
    t = _mm_sub_epi32(t, _mm_slli_epi32(bd, 1));
    t = _mm_sub_epi32(t, bd);
    __m128i m  = _mm_srai_epi32(t, 31);
    return _mm_sub_epi32(_mm_xor_si128(t, m), m);
}
static __forceinline int amt_hsum128(__m128i v) {
    __m128i sh = _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2));
    __m128i p  = _mm_add_epi32(v, sh);
    __m128i q  = _mm_shuffle_epi32(p, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(p, q));
}
static void amt_analyze_diff_avx2(
    uint64_t* result, const uchar4x* f0, const uchar4x* f1,
    int width, int height, int pitch) {
    uint64_t sum0 = 0, sum1 = 0;
    for (int y = 0; y < height; ++y) {
        // sum0: 5 rows of f0 as-is (y-2 .. y+2)
        const uchar4x* p0 = f0 + (size_t)(y - 2) * pitch;
        const uchar4x* p1 = f0 + (size_t)(y - 1) * pitch;
        const uchar4x* p2 = f0 + (size_t)(y + 0) * pitch;
        const uchar4x* p3 = f0 + (size_t)(y + 1) * pitch;
        const uchar4x* p4 = f0 + (size_t)(y + 2) * pitch;
        // sum1: parity-interleaved (y odd: f0,f1,f0,f1,f0 / y even: f1,f0,f1,f0,f1)
        const uchar4x* q0 = ((y & 1) ? p0 : f1 + (size_t)(y - 2) * pitch);
        const uchar4x* q1 = ((y & 1) ? f1 + (size_t)(y - 1) * pitch : p1);
        const uchar4x* q2 = ((y & 1) ? p2 : f1 + (size_t)(y + 0) * pitch);
        const uchar4x* q3 = ((y & 1) ? f1 + (size_t)(y + 1) * pitch : p3);
        const uchar4x* q4 = ((y & 1) ? p4 : f1 + (size_t)(y + 2) * pitch);
        // r028: dedup-widen between the p-set and q-set (10 -> 7-8 widens/iter).
        // y odd : q = (p0, f1[y-1], p2, f1[y+1], p4) -> 5 p-widens + 2 f1-widens
        // y even: q = (f1[y-2], p1, f1[y], p3, f1[y+2]) -> 5 p-widens + 3 f1-widens
        // i16 combe (|max| 1530), abs via vpabsw, madd flush to i32 every 20 iters
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        __m256i a16_0 = _mm256_setzero_si256(), a16_1 = _mm256_setzero_si256();
        int flush = 0;
        int x = 0;
        if (y & 1) {
            const uchar4x* f1b = f1 + (size_t)(y - 1) * pitch;
            const uchar4x* f1d = f1 + (size_t)(y + 1) * pitch;
            for (; x + 4 <= width; x += 4) {   // 4 groups (16px) at a time
                __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p0 + x)));
                __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p1 + x)));
                __m256i w2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p2 + x)));
                __m256i w3 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p3 + x)));
                __m256i w4 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p4 + x)));
                __m256i qb = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(f1b + x)));
                __m256i qd = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(f1d + x)));
                __m256i bd = _mm256_add_epi16(w1, w3);
                __m256i bdq = _mm256_add_epi16(qb, qd);
                // y odd: q = (p0, f1[y-1], p2, f1[y+1], p4) -> A/C/E terms shared with sum0
                __m256i ace = _mm256_add_epi16(_mm256_add_epi16(w0, _mm256_slli_epi16(w2, 2)), w4);
                __m256i t = _mm256_sub_epi16(ace, _mm256_add_epi16(bd, _mm256_slli_epi16(bd, 1)));
                __m256i t2 = _mm256_sub_epi16(ace, _mm256_add_epi16(bdq, _mm256_slli_epi16(bdq, 1)));
                a16_0 = _mm256_add_epi16(a16_0, _mm256_abs_epi16(t));
                a16_1 = _mm256_add_epi16(a16_1, _mm256_abs_epi16(t2));
                if (++flush == 20) {
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
                    a16_0 = _mm256_setzero_si256(); a16_1 = _mm256_setzero_si256();
                    flush = 0;
                }
            }
        } else {
            const uchar4x* f1a = f1 + (size_t)(y - 2) * pitch;
            const uchar4x* f1c = f1 + (size_t)(y + 0) * pitch;
            const uchar4x* f1e = f1 + (size_t)(y + 2) * pitch;
            for (; x + 4 <= width; x += 4) {   // 4 groups (16px) at a time
                __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p0 + x)));
                __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p1 + x)));
                __m256i w2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p2 + x)));
                __m256i w3 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p3 + x)));
                __m256i w4 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p4 + x)));
                __m256i qa = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(f1a + x)));
                __m256i qc = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(f1c + x)));
                __m256i qe = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(f1e + x)));
                __m256i bd = _mm256_add_epi16(w1, w3);
                __m256i t = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(w0, _mm256_slli_epi16(w2, 2)), w4),
                    _mm256_add_epi16(bd, _mm256_slli_epi16(bd, 1)));
                // y even: q = (f1a, p1, f1c, p3, f1e) -> B/D terms are w1/w3 (same as sum0's bd)
                __m256i t2 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(qa, _mm256_slli_epi16(qc, 2)), qe),
                    _mm256_add_epi16(bd, _mm256_slli_epi16(bd, 1)));
                a16_0 = _mm256_add_epi16(a16_0, _mm256_abs_epi16(t));
                a16_1 = _mm256_add_epi16(a16_1, _mm256_abs_epi16(t2));
                if (++flush == 20) {
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
                    a16_0 = _mm256_setzero_si256(); a16_1 = _mm256_setzero_si256();
                    flush = 0;
                }
            }
        }
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_0, ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a16_1, ones16));
        for (; x + 2 <= width; x += 2) {   // r024 i32 tail: 2 groups when width%4 >= 2
            acc0 = _mm256_add_epi32(acc0, amt_combe256(amt_to_int_m256(p0 + x), amt_to_int_m256(p1 + x),
                amt_to_int_m256(p2 + x), amt_to_int_m256(p3 + x), amt_to_int_m256(p4 + x)));
            acc1 = _mm256_add_epi32(acc1, amt_combe256(amt_to_int_m256(q0 + x), amt_to_int_m256(q1 + x),
                amt_to_int_m256(q2 + x), amt_to_int_m256(q3 + x), amt_to_int_m256(q4 + x)));
        }
        sum0 += (uint64_t)amt_hsum256(acc0);
        sum1 += (uint64_t)amt_hsum256(acc1);
        if (x < width) {   // last group when width is odd
            sum0 += amt_hsum128(amt_combe128(amt_to_int_m(p0[x]), amt_to_int_m(p1[x]),
                amt_to_int_m(p2[x]), amt_to_int_m(p3[x]), amt_to_int_m(p4[x])));
            sum1 += amt_hsum128(amt_combe128(amt_to_int_m(q0[x]), amt_to_int_m(q1[x]),
                amt_to_int_m(q2[x]), amt_to_int_m(q3[x]), amt_to_int_m(q4[x])));
        }
    }
    result[0] += sum0;
    result[1] += sum1;
}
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
        if (ref[0] != got[0] || ref[1] != got[1]) { bad++; printf("adiff fail w=%d h=%d: %llu/%llu vs %llu/%llu\n", width, height, (unsigned long long)ref[0], (unsigned long long)ref[1], (unsigned long long)got[0], (unsigned long long)got[1]); }
        cases++;
    }
    printf(bad ? "ADIFF IN-TREE FAIL (%d cases)\n" : "ADIFF IN-TREE PASS (%d cases)\n", cases);
    return bad ? 1 : 0;
}

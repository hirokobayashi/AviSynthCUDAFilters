// test_r022.cpp - TDD tests for UV-coef family AVX2 kernels (r022)
// Targets: cpu_merge_uvcoefs / cpu_apply_uvcoefs_420 (KFMFilterBase.cu),
//          cpu_and_coefs (MergeStatic.cu)
// Scalar refs: verbatim from sources. and_coefs math is float4 per lane
// (clamp(n,lo,hi) = max(lo, min(n, hi)); C-cast float->uchar = truncate).
// merge_uvcoefs AVX2 kernel supports logUV=(1,1) only (dispatch guards it).
// Build: cl /O2 /EHsc /arch:AVX2 test_r022.cpp /Fe:test_r022.exe
// Run:   test_r022.exe          (functional)
//        test_r022.exe bench    (scalar vs avx2 at 1440x1080 scale)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <immintrin.h>
#include <windows.h>

typedef uint32_t group_t;  // uchar4 proxy

static inline int g_lane(group_t g, int j) { return (g >> (8 * j)) & 0xFF; }
static inline group_t g_make(int l0, int l1, int l2, int l3) {
    return (group_t)((l0 & 0xFF) | ((l1 & 0xFF) << 8) | ((l2 & 0xFF) << 16) | ((group_t)(l3 & 0xFF) << 24));
}
static inline float clampf(float n, float lo, float hi) { return lo > (n < hi ? n : hi) ? lo : (n < hi ? n : hi); }

// ============================================================
// scalar references (verbatim)
// ============================================================
static void scalar_merge_uvcoefs(uint8_t* fY,
    const uint8_t* fU, const uint8_t* fV,
    int width, int height, int pitchY, int pitchUV, int logUVx, int logUVy) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int offUV = (x >> logUVx) + (y >> logUVy) * pitchUV;
            fY[x + y * pitchY] = max(fY[x + y * pitchY], max(fU[offUV], fV[offUV]));
        }
    }
}

// per-lane float math (== .cu float4 semantics)
static void scalar_and_coefs(group_t* dstp, const group_t* diffp,
    int width, int height, int pitch, float invcombe, float invdiff) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float combe[4], diff[4], tmp[4];
            for (int j = 0; j < 4; ++j) {
                float d = (float)g_lane(dstp[x + y * pitch], j);
                float s = (float)g_lane(diffp[x + y * pitch], j);
                combe[j] = clampf(d * invcombe + (-1.0f), -0.5f, 0.5f);
                diff[j] = clampf(s * (-invdiff) + 1.0f, -0.5f, 0.5f);
                tmp[j] = (combe[j] + diff[j]) > 0.0f ? (combe[j] + diff[j]) : 0.0f;
                tmp[j] = tmp[j] * 128.0f + 0.5f;
            }
            dstp[x + y * pitch] = g_make((int)tmp[0], (int)tmp[1], (int)tmp[2], (int)tmp[3]);
        }
    }
}

static void scalar_apply_uvcoefs_420(
    const uint8_t* fY, uint8_t* fU, uint8_t* fV,
    int widthUV, int heightUV, int pitchY, int pitchUV) {
    for (int y = 0; y < heightUV; ++y) {
        for (int x = 0; x < widthUV; ++x) {
            int v =
                fY[(x * 2 + 0) + (y * 2 + 0) * pitchY] + fY[(x * 2 + 1) + (y * 2 + 0) * pitchY] +
                fY[(x * 2 + 0) + (y * 2 + 1) * pitchY] + fY[(x * 2 + 1) + (y * 2 + 1) * pitchY];
            fU[x + y * pitchUV] = fV[x + y * pitchUV] = (v + 2) >> 2;
        }
    }
}

// ============================================================
// AVX2 kernels (same code as the .cu insertion)
// ============================================================
// ---- merge_uvcoefs (u8, logUV=1): 64 Y-bytes/iter via UV byte doubling ----
static void amt_merge_uvcoefs_avx2(uint8_t* fY,
    const uint8_t* fU, const uint8_t* fV,
    int width, int height, int pitchY, int pitchUV) {
    for (int y = 0; y < height; ++y) {
        uint8_t* rY = fY + y * pitchY;
        const uint8_t* rU = fU + (y >> 1) * pitchUV;
        const uint8_t* rV = fV + (y >> 1) * pitchUV;
        int x = 0;
        for (; x + 64 <= width; x += 64) {
            __m256i u = _mm256_loadu_si256((const __m256i*)(rU + (x >> 1)));
            __m256i v = _mm256_loadu_si256((const __m256i*)(rV + (x >> 1)));
            __m256i m = _mm256_max_epu8(u, v);
            __m256i mlo = _mm256_unpacklo_epi8(m, m);
            __m256i mhi = _mm256_unpackhi_epi8(m, m);
            __m256i uvd0 = _mm256_permute2x128_si256(mlo, mhi, 0x20);
            __m256i uvd1 = _mm256_permute2x128_si256(mlo, mhi, 0x31);
            __m256i y0 = _mm256_loadu_si256((const __m256i*)(rY + x));
            __m256i y1 = _mm256_loadu_si256((const __m256i*)(rY + x + 32));
            _mm256_storeu_si256((__m256i*)(rY + x), _mm256_max_epu8(y0, uvd0));
            _mm256_storeu_si256((__m256i*)(rY + x + 32), _mm256_max_epu8(y1, uvd1));
        }
        for (; x < width; ++x) {
            int offUV = (x >> 1) + (y >> 1) * pitchUV;
            uint8_t m = fU[offUV] > fV[offUV] ? fU[offUV] : fV[offUV];
            rY[x] = rY[x] > m ? rY[x] : m;
        }
    }
}

// ---- and_coefs (uchar4, 16 groups/iter = 8 x 8-byte sub-chunks, float domain) ----
static __forceinline void amt_store8bytes(uint8_t* p, __m256i v) {
    const __m256i sel = _mm256_setr_epi8(0,4,8,12, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1,
                                          0,4,8,12, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1, (char)-1,(char)-1,(char)-1,(char)-1);
    __m256i b = _mm256_shuffle_epi8(v, sel);
    *(int32_t*)(p)     = _mm_cvtsi128_si32(_mm256_castsi256_si128(b));
    *(int32_t*)(p + 4) = _mm_cvtsi128_si32(_mm256_extracti128_si256(b, 1));
}
static void amt_and_coefs_avx2(group_t* dstp, const group_t* diffp,
    int width, int height, int pitch, float invcombe, float invdiff) {
    const __m256 vm05 = _mm256_set1_ps(-0.5f);
    const __m256 vp05 = _mm256_set1_ps(0.5f);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vm1 = _mm256_set1_ps(-1.0f);
    const __m256 v128 = _mm256_set1_ps(128.0f);
    const __m256 v05h = _mm256_set1_ps(0.5f);
    const __m256 vinc = _mm256_set1_ps(invcombe);
    const __m256 vninv = _mm256_set1_ps(-invdiff);
    const __m256 vzero = _mm256_setzero_ps();
    for (int y = 0; y < height; ++y) {
        uint8_t* rd = (uint8_t*)(dstp + y * pitch);
        const uint8_t* rs = (const uint8_t*)(diffp + y * pitch);
        int nb = width * 4;
        int b = 0;
        for (; b + 64 <= nb; b += 64) {
            for (int k = 0; k < 8; ++k) {
                __m256i di = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rd + b + 8 * k)));
                __m256i si = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(rs + b + 8 * k)));
                __m256 df = _mm256_cvtepi32_ps(di);
                __m256 sf = _mm256_cvtepi32_ps(si);
                __m256 combe = _mm256_mul_ps(df, vinc);
                combe = _mm256_add_ps(combe, vm1);
                combe = _mm256_max_ps(_mm256_min_ps(combe, vp05), vm05);
                __m256 dif = _mm256_mul_ps(sf, vninv);
                dif = _mm256_add_ps(dif, vone);
                dif = _mm256_max_ps(_mm256_min_ps(dif, vp05), vm05);
                __m256 t = _mm256_add_ps(combe, dif);
                t = _mm256_max_ps(t, vzero);
                t = _mm256_mul_ps(t, v128);
                t = _mm256_add_ps(t, v05h);
                __m256i ti = _mm256_cvttps_epi32(t);
                amt_store8bytes(rd + b + 8 * k, ti);
            }
        }
        int xg = b >> 2;
        for (; xg < width; ++xg) {
            group_t dg = dstp[xg + y * pitch], sg = diffp[xg + y * pitch];
            float combe[4], diff[4], tmp[4];
            for (int j = 0; j < 4; ++j) {
                combe[j] = clampf((float)g_lane(dg, j) * invcombe + (-1.0f), -0.5f, 0.5f);
                diff[j] = clampf((float)g_lane(sg, j) * (-invdiff) + 1.0f, -0.5f, 0.5f);
                tmp[j] = (combe[j] + diff[j]) > 0.0f ? (combe[j] + diff[j]) : 0.0f;
                tmp[j] = tmp[j] * 128.0f + 0.5f;
            }
            dstp[xg + y * pitch] = g_make((int)tmp[0], (int)tmp[1], (int)tmp[2], (int)tmp[3]);
        }
    }
}

// ---- apply_uvcoefs_420 (u8): 16 UV outputs/iter from 2 x 32B Y rows ----
static void amt_apply_uvcoefs_420_avx2(
    const uint8_t* fY, uint8_t* fU, uint8_t* fV,
    int widthUV, int heightUV, int pitchY, int pitchUV) {
    const __m256i v2 = _mm256_set1_epi16(2);
    const __m256i v00ff = _mm256_set1_epi16(0x00FF);
    for (int y = 0; y < heightUV; ++y) {
        const uint8_t* r0 = fY + (2 * y + 0) * pitchY;
        const uint8_t* r1 = fY + (2 * y + 1) * pitchY;
        uint8_t* ru = fU + y * pitchUV;
        uint8_t* rv = fV + y * pitchUV;
        int x = 0;
        for (; x + 16 <= widthUV; x += 16) {
            __m256i a = _mm256_loadu_si256((const __m256i*)(r0 + 2 * x));
            __m256i b = _mm256_loadu_si256((const __m256i*)(r1 + 2 * x));
            __m256i s0 = _mm256_add_epi16(_mm256_and_si256(a, v00ff), _mm256_srli_epi16(a, 8));
            __m256i s1 = _mm256_add_epi16(_mm256_and_si256(b, v00ff), _mm256_srli_epi16(b, 8));
            __m256i t = _mm256_add_epi16(_mm256_add_epi16(s0, s1), v2);
            t = _mm256_srli_epi16(t, 2);
            __m128i out8 = _mm_packus_epi16(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
            _mm_storeu_si128((__m128i*)(ru + x), out8);
            _mm_storeu_si128((__m128i*)(rv + x), out8);
        }
        for (; x < widthUV; ++x) {
            int v = r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1];
            uint8_t val = (uint8_t)((v + 2) >> 2);
            ru[x] = val;
            rv[x] = val;
        }
    }
}

// ============================================================
// TESTS
// ============================================================
static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static inline uint64_t rnd() {
    g_state ^= g_state << 13; g_state ^= g_state >> 7; g_state ^= g_state << 17;
    return g_state;
}
static int g_fail = 0, g_total = 0;
static void report(const char* name, long long cases, int bad) {
    ++g_total;
    printf("  %-30s cases=%lld bad=%d %s\n", name, cases, bad, bad ? "FAIL" : "PASS");
    if (bad) ++g_fail;
}
static void fill_u8(uint8_t* p, size_t n, int pat, int salt) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t v;
        if (pat == 0) v = (uint8_t)rnd();
        else if (pat == 1) v = 0;
        else if (pat == 2) v = 255;
        else if (pat == 3) v = (uint8_t)((i + salt) & 0xFF);
        else v = (uint8_t)(i * 7 + salt);
        p[i] = v;
    }
}
static void fill_g(group_t* p, size_t n, int pat, int salt) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t v;
        if (pat == 0) v = (uint32_t)rnd();
        else if (pat == 1) v = 0;
        else if (pat == 2) v = 0xFFFFFFFFu;
        else if (pat == 3) v = ((i + salt) & 1) ? 0xFFFFFFFFu : 0;
        else v = (uint32_t)(i * 13 + salt * 7);
        p[i] = v;
    }
}

static void test_merge_uvcoefs() {
    int bad = 0; long long cases = 0;
    const int widths[] = { 1, 2, 3, 63, 64, 65, 127, 128, 129, 256 };
    const int heights[] = { 1, 2, 3, 5 };
    for (int wi = 0; wi < 10; ++wi) {
        int w = widths[wi];
        for (int hi = 0; hi < 4; ++hi) {
            int h = heights[hi];
            for (int pi = 0; pi < 2; ++pi) {
                int pitchY = w + pi + 1, pitchUV = w / 2 + pi + 1;
                size_t ny = (size_t)pitchY * (h + 2) + 64, nu = (size_t)pitchUV * (h / 2 + 3) + 64;
                uint8_t* sy = (uint8_t*)malloc(ny), * su = (uint8_t*)malloc(nu), * sv = (uint8_t*)malloc(nu);
                uint8_t* ry = (uint8_t*)malloc(ny);
                for (int pat = 0; pat < 5; ++pat) {
                    fill_u8(sy, ny, pat, 1); fill_u8(su, nu, pat, 2); fill_u8(sv, nu, pat, 3);
                    memcpy(ry, sy, ny);
                    scalar_merge_uvcoefs(sy, su, sv, w, h, pitchY, pitchUV, 1, 1);
                    amt_merge_uvcoefs_avx2(ry, su, sv, w, h, pitchY, pitchUV);
                    ++cases;
                    if (memcmp(sy, ry, ny) != 0) {
                        ++bad;
                        if (bad <= 2) printf("    merge_uv mismatch w=%d h=%d pitchY=%d pat=%d\n", w, h, pitchY, pat);
                    }
                }
                free(sy); free(su); free(sv); free(ry);
            }
        }
    }
    report("merge_uvcoefs (u8 logUV=1)", cases, bad);
}

static void test_and_coefs() {
    int bad = 0; long long cases = 0;
    const int widths[] = { 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64 };
    const int heights[] = { 1, 2, 3, 5 };
    const float ths[][2] = { {30.0f, 15.0f}, {7.5f, 1.5f}, {1.0e-6f, 1.0e6f}, {1.0f, 1.0f} };
    for (int wi = 0; wi < 15; ++wi) {
        int w = widths[wi];
        for (int hi = 0; hi < 4; ++hi) {
            int h = heights[hi];
            for (int pi = 0; pi < 2; ++pi) {
                int pitch = w + 1 + pi * 3;
                size_t np = (size_t)pitch * (h + 2) + 16;
                group_t* sd = (group_t*)malloc(np * 4), * ss = (group_t*)malloc(np * 4);
                group_t* rd = (group_t*)malloc(np * 4);
                for (int pat = 0; pat < 5; ++pat) {
                    for (int ti = 0; ti < 4; ++ti) {
                        float invcombe = 1.0f / ths[ti][0], invdiff = 1.0f / ths[ti][1];
                        fill_g(sd, np, pat, 1); fill_g(ss, np, pat, 2);
                        memcpy(rd, sd, np * 4);
                        scalar_and_coefs(sd, ss, w, h, pitch, invcombe, invdiff);
                        amt_and_coefs_avx2(rd, ss, w, h, pitch, invcombe, invdiff);
                        ++cases;
                        if (memcmp(sd, rd, np * 4) != 0) {
                            ++bad;
                            if (bad <= 3) {
                                printf("    and_coefs mismatch w=%d h=%d pitch=%d pat=%d th=%d at:", w, h, pitch, pat, ti);
                                int shown = 0;
                                for (size_t i = 0; i < np && shown < 3; ++i)
                                    if (sd[i] != rd[i]) { printf(" [%zu]%08x!=%08x", i, sd[i], rd[i]); ++shown; }
                                printf("\n");
                            }
                        }
                    }
                }
                free(sd); free(ss); free(rd);
            }
        }
    }
    report("and_coefs (uchar4 float)", cases, bad);
}

static void test_apply_uvcoefs() {
    int bad = 0; long long cases = 0;
    const int wUVs[] = { 1, 2, 3, 7, 8, 9, 15, 16, 17, 180 };
    const int hUVs[] = { 1, 2, 3, 5 };
    for (int wi = 0; wi < 10; ++wi) {
        int wuv = wUVs[wi];
        for (int hi = 0; hi < 4; ++hi) {
            int huv = hUVs[hi];
            for (int pi = 0; pi < 2; ++pi) {
                int pitchY = wuv * 2 + pi + 1, pitchUV = wuv + pi + 1;
                size_t ny = (size_t)pitchY * (huv * 2 + 2) + 64, nu = (size_t)pitchUV * (huv + 2) + 64;
                uint8_t* sy = (uint8_t*)malloc(ny);
                uint8_t* ru0 = (uint8_t*)malloc(nu), * rv0 = (uint8_t*)malloc(nu);
                uint8_t* ru1 = (uint8_t*)malloc(nu), * rv1 = (uint8_t*)malloc(nu);
                for (int pat = 0; pat < 5; ++pat) {
                    fill_u8(sy, ny, pat, 4);
                    memset(ru0, 0xAB, nu); memset(rv0, 0xAB, nu);
                    memset(ru1, 0xAB, nu); memset(rv1, 0xAB, nu);
                    scalar_apply_uvcoefs_420(sy, ru0, rv0, wuv, huv, pitchY, pitchUV);
                    amt_apply_uvcoefs_420_avx2(sy, ru1, rv1, wuv, huv, pitchY, pitchUV);
                    ++cases;
                    if (memcmp(ru0, ru1, nu) != 0 || memcmp(rv0, rv1, nu) != 0) {
                        ++bad;
                        if (bad <= 2) printf("    apply_uv mismatch wUV=%d hUV=%d pitchY=%d pat=%d\n", wuv, huv, pitchY, pat);
                    }
                }
                free(sy); free(ru0); free(rv0); free(ru1); free(rv1);
            }
        }
    }
    report("apply_uvcoefs_420 (u8)", cases, bad);
}

static double now_ms() {
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return 1000.0 * t.QuadPart / f.QuadPart;
}
static void bench() {
    const int w = 1440, h = 1080, pitchY = 1440, pitchUV = 720;
    int wuv = 720, huv = 540;
    uint8_t* Y = (uint8_t*)_aligned_malloc((size_t)pitchY * (h + 2) + 64, 32);
    uint8_t* U = (uint8_t*)_aligned_malloc((size_t)pitchUV * (huv + 2) + 64, 32);
    uint8_t* V = (uint8_t*)_aligned_malloc((size_t)pitchUV * (huv + 2) + 64, 32);
    group_t* D = (group_t*)_aligned_malloc((size_t)(w / 4) * (h + 2) * 4 + 64, 32);
    group_t* S = (group_t*)_aligned_malloc((size_t)(w / 4) * (h + 2) * 4 + 64, 32);
    for (size_t i = 0; i < (size_t)pitchY * (h + 2) + 64; ++i) Y[i] = (uint8_t)rnd();
    for (size_t i = 0; i < (size_t)pitchUV * (huv + 2) + 64; ++i) { U[i] = (uint8_t)rnd(); V[i] = (uint8_t)rnd(); }
    for (size_t i = 0; i < (size_t)(w / 4) * (h + 2) + 16; ++i) { D[i] = (uint32_t)rnd(); S[i] = (uint32_t)rnd(); }
    const int iters = 50;
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i) scalar_merge_uvcoefs(Y, U, V, w, h, pitchY, pitchUV, 1, 1);
    double t1 = now_ms();
    for (int i = 0; i < iters; ++i) amt_merge_uvcoefs_avx2(Y, U, V, w, h, pitchY, pitchUV);
    double t2 = now_ms();
    for (int i = 0; i < iters; ++i) scalar_and_coefs(D, S, w / 4, h, w / 4, 1.0f / 30.0f, 1.0f / 15.0f);
    double t3 = now_ms();
    for (int i = 0; i < iters; ++i) amt_and_coefs_avx2(D, S, w / 4, h, w / 4, 1.0f / 30.0f, 1.0f / 15.0f);
    double t4 = now_ms();
    for (int i = 0; i < iters; ++i) scalar_apply_uvcoefs_420(Y, U, V, wuv, huv, pitchY, pitchUV);
    double t5 = now_ms();
    for (int i = 0; i < iters; ++i) amt_apply_uvcoefs_420_avx2(Y, U, V, wuv, huv, pitchY, pitchUV);
    double t6 = now_ms();
    printf("merge_uvcoefs   : scalar %.1f ms  avx2 %.1f ms  (%.2fx)\n", t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1));
    printf("and_coefs       : scalar %.1f ms  avx2 %.1f ms  (%.2fx)\n", t3 - t2, t4 - t3, (t3 - t2) / (t4 - t3));
    printf("apply_uvcoefs   : scalar %.1f ms  avx2 %.1f ms  (%.2fx)\n", t5 - t4, t6 - t5, (t5 - t4) / (t6 - t5));
    _aligned_free(Y); _aligned_free(U); _aligned_free(V); _aligned_free(D); _aligned_free(S);
}

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "bench")) { bench(); return 0; }
    printf("r022 functional tests (UV-coef family AVX2)\n");
    test_merge_uvcoefs();
    test_and_coefs();
    test_apply_uvcoefs();
    printf("\n%s (%d test groups, %d failed)\n", g_fail ? "TESTS_FAILED" : "ALL_TESTS_PASSED", g_total, g_fail);
    return g_fail ? 1 : 0;
}

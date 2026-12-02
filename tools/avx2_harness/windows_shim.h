// windows_shim.h — QueryPerformanceCounter/Frequency on POSIX (gettime-based)
// so the r017–r022 tests build with g++ without win32. MSVC uses the real one.
#pragma once
#include <ctime>
#include <cstdlib>
#include <cstdint>

typedef struct LARGE_INTEGER_S { long long QuadPart; } LARGE_INTEGER;

static inline int QueryPerformanceCounter(LARGE_INTEGER* out) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    out->QuadPart = (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
    return 1;
}
static inline int QueryPerformanceFrequency(LARGE_INTEGER* out) {
    out->QuadPart = 1000000000LL; // ns
    return 1;
}
// CRT allocation shims (tests only ever free with _aligned_free)
static inline void* _aligned_malloc(size_t size, size_t alignment) {
    void* p = nullptr;
    if (posix_memalign(&p, alignment < sizeof(void*) ? sizeof(void*) : alignment, size) != 0) return nullptr;
    return p;
}
static inline void _aligned_free(void* p) { free(p); }

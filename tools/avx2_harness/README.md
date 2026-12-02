# AVX2 kernel harness — KFM r010–r034 series

Self-contained test & benchmark kit for the AVX2 CPU-path kernels of the KFM
filters. The kernels now live in dedicated translation units —
`KFM/CombingAnalyzeAVX2.cpp`, `KFM/DecombeUCFAVX2.cpp`,
`KFM/KFMFilterBaseAVX2.cpp`, `KFM/MergeStaticAVX2.cpp` (with `KFMVectorCompat.h`
providing CUDA-vector-type shims for plain C++) — with runtime dispatch sites
added to `KFM/CombingAnalyze.cu`, `KFM/DecombeUCF.cu`, `KFM/KFMFilterBase.cu`,
`KFM/MergeStatic.cu`, and build wiring in `KFM/meson.build` / `KFM/KFM.vcxproj` /
`KFM/KFM.vcxproj.filters`. Earlier rounds of the series kept the kernels inline
in the `.cu` files; the TU extraction preserved the kernel text (verified
bit-exact post-refactor by the `verify_infork_*` suite).

Every `.cpp` here is self-contained (scalar references are verbatim ports of the
pre-AVX2 `cpu_*` functions). No CUDA headers or KFM build required.

## Layout

| file | covers | notes |
|---|---|---|
| `test_r017.cpp` | noise_clip, clean_super, average | TDD, functional + bench mode |
| `test_r018.cpp` | remove_combe2 | 101,000+ BinomialMerge cases |
| `test_r019.cpp` | analyze_noise (SAD) | |
| `test_r020.cpp` | analyze_frame (SAD two-pass) | |
| `test_r022.cpp` | and_coefs, merge_uvcoefs, apply_uvcoefs_420 | 400+ cases |
| `test_r024.cpp` | r024 recommendations ①–⑥ | functional + `bench` arg |
| `test_r025.cpp` | calc_combe 256-bit, noise_clip pack, average 4-op | |
| `test_r026.cpp` | intermediate round | |
| `test_r027.cpp` | ③ analyze_diff i16 / ④ remove_combe2 unified pack | Part A/B/C |
| `test_r028.cpp` | analyze_noise frame accumulators, analyze_diff dedup-widen | |
| `test_r029.cpp` | analyze_frame single-pass, merge_static i16 | Part A/B/C |
| `test_r030.cpp` | analyze_frame pack-based SIMD store epilogue + zeroupper | Part A (scalar)/A2 (clamp extremes)/B (r029 equiv) + bench |
| `test_r032.cpp` | NT (streaming) store A/B: compare/min/merge kernels, S1 resident vs S2 streaming | correctness (NT == storeu) + bench |
| `test_r033.cpp` | convert_uint16 SIMD shift (16 u16/iter) | correctness (SIMD == scalar, all 6 instantiations) + bench |
| `test_r034.cpp` | remove_combe2 + compare/min/merge overlapping right-aligned tail (#3 y-tiling verdict: not adopted) | correctness vs scalar (200+24) + tail bench |
| `test_r034_ytiling_rejected.cpp` | REJECTED #3 prototype: y-tiling register-carry remove_combe2 (kept as evidence for the not-adopted verdict) | correctness vs scalar (190 cases); bench showed fast-path regression |
| `verify_intree.cpp` | in-tree text extraction → bit-exact vs scalar | extract kernel text from the working tree, compile, diff |
| `verify_frame_r029.cpp` | analyze_frame r029 vs r024 vs scalar | boundary nBlkX sweep |
| `verify_frame_r034.cpp` | remove_combe2 vs scalar (overlapping tail) | supersedes `verify_rc2_r027.cpp` as the r034 gate |
| `bench_fn_r034.cpp` | remove_combe2 per-function bench (legacy vs r034 tail) | W=1440/720 × active 0/0.5/1.0 |
| `verify_infork_frame.cpp` / `_noise` / `_adiff` / `_frame029` / `_calc` | **post-refactor** in-tree verifies: extract the *actual* TU kernel text (`KFM/*AVX2.cpp`) + scalar refs from the `.cu` files → bit-exact | this is the current gate; all PASS (2026-10-17), superseding the pre-refactor `verify_intree` flow |
| `verify_adiff_r027.cpp` / `verify_merge_r029.cpp` / `verify_noise_r028.cpp` | per-kernel bit-exact (regenerated TUs all pass) | |
| `cuda_shim.h` / `windows_shim.h` | header shims for MSVC-side standalone builds | |
| `verify_rc2_r027.cpp` | per-kernel bit-exact, **legacy** | remove_combe2's current coverage lives in `test_r034.cpp` + `verify_frame_r034.cpp`; this r027-era generator predates the overlapping tail (width%4==0) and fails on w=100. Keep for history; do not use as the gate. |
| `mk_verify_*.py` | generate in-tree verify sources from the working tree | run before `verify_intree`-style builds |
| `build_r02*_test.cmd` | MSVC (aoba) build lines | dual-toolchain decision gate |
| `build_r029_intree.cmd` | MSVC build+run of the in-tree verify TUs | frame/merge, FRAME_/MERGE_EXIT_ logging |

## Quick start (WSL / g++)

Primary entry point — handles per-test include paths automatically:

```bash
cd tools/avx2_harness
./run_all.sh          # functional: builds & runs all 5 in-fork verifies + 15 tests, summarizes
./run_all.sh bench    # throughput mode where supported
```

Manual loop (if not using run_all.sh): r017–r022 need the compat shims
(`-Icompat`), r024+ are dependency-free:

```bash
cd tools/avx2_harness
g++ -O2 -mavx2 -Icompat -I. -o t17 test_r017.cpp && ./t17   # old series
g++ -O2 -mavx2 -o t24 test_r024.cpp && ./t24 bench          # new series
```

## Quick start (MSVC / aoba — the decision gate)

Run the whole suite (functional + bench for all tests):

```
C:\tools\harness\harness_run_all.cmd    (deploy a copy of this kit to C:\tools\harness first)
```

Include-path rule (learned the hard way; encoded in harness_run_all.cmd):
- `test_r017`–`test_r019` include `<cuda_runtime_api.h>` and `<windows.h>` —
  resolve from the CUDA toolkit: `-I C:\tools\cuda124\v12.4\include`.
- `test_r020`–`test_r029` need **no extra include**: only r020/r022 include
  `<windows.h>` (resolved from the Windows SDK), r024–r029 use `<chrono>` and
  no Windows header at all. **Never `-Icompat`**: compat's `windows.h`
  shadows the SDK one and its POSIX QPC shim (CLOCK_MONOTONIC /
  clock_gettime / posix_memalign) does not compile under MSVC.
- The harness sources use `__restrict` (MSVC spelling) — `__restrict__`
  (GNU) compiles under g++ but breaks MSVC with a misleading far-off C2146.

Single-test example:

```
cl /O2 /EHsc /arch:AVX2 test_r027.cpp
test_r027.exe
```

> **Rule (established r027):** optimization adopt/reject decisions must be made
> on aoba MSVC actual measurements. WSL g++ numbers can invert (e.g. the
> rejected analyze_frame sliding-window: 1.03–1.18x on g++, 0.83–0.94x on MSVC).

## Standard review workflow for future agents

1. **TDD**: write/extend a `test_r0NN.cpp` (scalar ref verbatim from KFM source),
   all cases PASS on g++ before touching the kernel.
2. **In-tree verify**: `mk_verify_*.py` extracts the *actual* kernel text from
   the working tree into a standalone source → compile → bit-exact diff.
   Guards against harness/kernel drift.
3. **MSVC**: build with the `build_*.cmd` line, run functional tests.
4. **A/B dll** (E2E): alternate runs old vs new dll, confirm identical output
   bitrate (bit-exact kernels ⇒ identical encode).
5. **Perf verdict on MSVC only.**

## Known context

- Branch: master @ 0.7.6, working tree has the AVX2 series uncommitted: 8
  modified files (dispatch sites + build wiring) + 9 new files (the
  `KFM/*AVX2.cpp/.h` TUs and `KFMVectorCompat.h`), snapshot kept as
  `r_series_r010-r034_review.diff` (untracked review log).
- Semantic note: `cpu_merge_static_avx2` (r029) clamps flag coef c ≤ 128 —
  matches the in-pipeline producer guarantee (`and_coefs` output ≤ 128), but
  CPU-scalar/GPU paths still take the old wrapped behavior for out-of-spec
  c > 128 user clips (see review log; follow-up optional).
- Semantic note (accepted, r034 review #2): `cpu_and_coefs_avx2`'s
  `min_ps/max_ps` clamp maps NaN to 0.5, while the scalar ternary clamp
  propagates NaN (which the later `max(NaN,0)` ternary turns into 0).
  Reachable only with degenerate `KAnalyzeStatic` thresholds (thcombe/thdiff
  = 0 or < ~1e-38 → 1/x = inf; NaN then needs a 0×inf product). Finite
  nonzero thresholds are bit-identical in all paths; GPU agrees with the
  CPU scalar.
- Harness gotchas learned the hard way: uchar2 pitch is in 2-byte units;
  analyze_diff/analyze_frame need y-2..y+2 headroom rows; noise_clip's second
  vector is at byte offset +32 (groups +8); merge_static in-place test needs an
  input snapshot.
- Dual-toolchain portability (r029, found when first running the verify TUs on
  MSVC): `__restrict__` (double trailing underscore) is a GNU extension — MSVC
  spells it `__restrict`, and an unknown token in a declarator surfaces as a
  misleading C2146 far from the real cause. `mk_verify_frame.py` normalizes the
  spelling when extracting. Also, the AVX2-dispatch strip in the generator
  must match CRLF (`#endif\r?\n`, plus an `IsAVX2Available`-absent assert) —
  with an LF-only pattern the strip silently never happens, which g++ masks
  because `defined(_MSC_VER)` is false there (the "reference" would compile
  the scalar path anyway). On MSVC an unstripped dispatch turns the test
  self-referential: the reference would call the kernel under test.
- `build_r02*_test.cmd` and `mk_verify_*.py` contain hardcoded machine paths
  (aoba: `C:\tools\cuda124\...`, WSL `/tmp/...`). They were authored for their
  original machines; adjust paths for your environment.
- If committing this kit: `*.bin`, `*.log`, `*.o` are build artifacts (see
  `.gitignore` in this directory) and should stay out of version control.

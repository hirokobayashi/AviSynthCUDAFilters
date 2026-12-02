#!/usr/bin/env bash
# Build & run every functional test in this directory (WSL/g++ path).
# Usage: ./run_all.sh [bench]
set -u
cd "$(dirname "$0")"
MODE="${1:-}"
TESTS="verify_infork_frame verify_infork_noise verify_infork_adiff verify_infork_frame029 verify_infork_calc test_r017 test_r018 test_r019 test_r020 test_r022 test_r024 test_r025 test_r026 test_r027 test_r028 test_r029 test_r030 test_r032 test_r033 test_r034"
pass=0; fail=0; skip=0
for t in $TESTS; do
  if [ ! -f "$t.cpp" ]; then skip=$((skip+1)); echo "SKIP $t (missing)"; continue; fi
  # r017-r022 need the compat shims (cuda types / QPC); r024+ are dependency-free
  inc="-I."
  case "$t" in test_r017|test_r018|test_r019|test_r020|test_r022) inc="-I. -Icompat";; esac
  if ! g++ -O2 -mavx2 -mpopcnt $inc -o "$t.bin" "$t.cpp" 2> "$t.build.log"; then
    fail=$((fail+1)); echo "BUILD-FAIL $t"; head -3 "$t.build.log"; continue
  fi
  if ./"$t.bin" $MODE > "$t.run.log" 2>&1; then
    pass=$((pass+1)); echo "PASS $t"
  else
    fail=$((fail+1)); echo "FAIL  $t"; tail -5 "$t.run.log"
  fi
done
echo "----------------------------------------"
echo "result: $pass pass, $fail fail, $skip skip (mode: ${MODE:-functional})"
if [ "$fail" -ne 0 ] || [ "$pass" -eq 0 ]; then
  exit 1   # failure OR nothing ran (all-skip must not read as green)
fi
exit 0

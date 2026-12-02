@echo off
rem Run the full avx2_harness suite on MSVC (aoba), functional + bench mode.
rem r017-r019 include <cuda_runtime_api.h> and <windows.h>: resolve from the
rem CUDA toolkit include (real headers). r020-r029 include <windows.h> only:
rem resolve from the Windows SDK (NO -Icompat, whose POSIX QPC shim breaks
rem under MSVC). r024+ are otherwise dependency-free.
setlocal enabledelayedexpansion
cd /d "%~dp0"
call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\Tools\VsDevCmd.bat" -arch=amd64 >nul 2>&1
set LOG=C:\tools\harness\harness_all.log
echo === HARNESS RUN %date% %time% === > %LOG%
set TESTS=test_r017 test_r018 test_r019 test_r020 test_r022 test_r024 test_r025 test_r026 test_r027 test_r028 test_r029 test_r030 test_r032 test_r033 test_r034
set pass=0
set fail=0
for %%T in (%TESTS%) do (
  if not exist %%T.cpp (echo SKIP %%T missing >> %LOG%) else (
    set inc=
    if %%T==test_r017 set inc=-I C:\tools\cuda124\v12.4\include
    if %%T==test_r018 set inc=-I C:\tools\cuda124\v12.4\include
    if %%T==test_r019 set inc=-I C:\tools\cuda124\v12.4\include
    echo --- BUILD %%T --- >> %LOG%
    cl /nologo /O2 /EHsc /arch:AVX2 !inc! /Fe:%%T.exe %%T.cpp >> %LOG% 2>&1
    if not exist %%T.exe (
      set /a fail+=1
      echo BUILD-FAIL %%T >> %LOG%
    ) else (
      echo --- RUN %%T functional --- >> %LOG%
      %%T.exe >> %LOG% 2>&1
      if errorlevel 1 (set /a fail+=1 & echo FAIL %%T >> %LOG%) else (set /a pass+=1 & echo PASS %%T >> %LOG%)
      echo --- RUN %%T bench --- >> %LOG%
      %%T.exe bench >> %LOG% 2>&1
    )
  )
)
echo === RESULT: !pass! pass !fail! fail === >> %LOG%
echo HARNESS_EXIT_%ERRORLEVEL%

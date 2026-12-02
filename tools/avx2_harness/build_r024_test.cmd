@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\Tools\VsDevCmd.bat" -arch=amd64 >nul 2>&1
cd /d C:\tools\simd_test
cl /O2 /EHsc /arch:AVX2 /Fe:test_r024.exe test_r024.cpp > build_r024.log 2>&1
echo BUILD_EXIT_%ERRORLEVEL%

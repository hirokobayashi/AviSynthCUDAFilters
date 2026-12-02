@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\Tools\VsDevCmd.bat" -arch=amd64 >nul 2>&1
cl /nologo /O2 /EHsc /arch:AVX2 /Fe:C:\tools\test_r025.exe C:\tools\test_r025.cpp > C:\tools\r025_test_log.txt 2>&1
cl /nologo /O2 /EHsc /arch:AVX2 /Fe:C:\tools\test_r026.exe C:\tools\test_r026.cpp >> C:\tools\r025_test_log.txt 2>&1
C:\tools\test_r025.exe >> C:\tools\r025_test_log.txt 2>&1
C:\tools\test_r026.exe >> C:\tools\r025_test_log.txt 2>&1
echo TEST_EXIT_%ERRORLEVEL% >> C:\tools\r025_test_log.txt

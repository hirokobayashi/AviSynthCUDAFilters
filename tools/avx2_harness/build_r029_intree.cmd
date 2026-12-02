@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\Tools\VsDevCmd.bat" -arch=amd64 >nul 2>&1
cl /nologo /O2 /EHsc /arch:AVX2 /Fe:C:\tools\verify_frame_r029.exe C:\tools\verify_frame_r029.cpp > C:\tools\r029_intree_log.txt 2>&1
if not exist C:\tools\verify_frame_r029.exe (echo FRAME_BUILD_FAIL >> C:\tools\r029_intree_log.txt & exit /b 1)
C:\tools\verify_frame_r029.exe >> C:\tools\r029_intree_log.txt 2>&1
echo FRAME_EXIT_%ERRORLEVEL% >> C:\tools\r029_intree_log.txt
cl /nologo /O2 /EHsc /arch:AVX2 /Fe:C:\tools\verify_merge_r029.exe C:\tools\verify_merge_r029.cpp >> C:\tools\r029_intree_log.txt 2>&1
if not exist C:\tools\verify_merge_r029.exe (echo MERGE_BUILD_FAIL >> C:\tools\r029_intree_log.txt & exit /b 1)
C:\tools\verify_merge_r029.exe >> C:\tools\r029_intree_log.txt 2>&1
echo MERGE_EXIT_%ERRORLEVEL% >> C:\tools\r029_intree_log.txt

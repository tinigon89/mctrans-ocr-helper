@echo off
setlocal
rem ---------------------------------------------------------------------------
rem Dong goi ban phat hanh cua MC-Trans OCR helper (tu 0.2.0).
rem Ket qua: dist\mctrans-ocr-helper-windows-cuda.zip
rem
rem TEN FILE ZIP VA TEN FILE EXE LA GIAO KEO VOI CAC BAN DA PHAT HANH: nut cap nhat
rem cua helper 0.1.x va cua ban nay tim asset co chu "windows-cuda" va lay
rem "mctrans-ocr-helper.exe" o goc file zip (src\update.rs). Dung doi.
rem
rem Khong kem DLL nao: CUDA, libtorch, llama.cpp duoc tai ve luc chay lan dau.
rem Can: Rust (rust-toolchain.toml tu chon ban), LLVM (libclang), NASM trong .tools\.
rem ---------------------------------------------------------------------------
cd /d "%~dp0"
if exist ".tools\nasm-2.16.03\nasm.exe" set "PATH=%~dp0.tools\nasm-2.16.03;%PATH%"

echo === build release ===
cargo build --release
if errorlevel 1 (
  echo BUILD LOI
  exit /b 1
)

echo === gom file ===
set "DIST=dist\mctrans-ocr-helper-windows-cuda"
if exist "%DIST%" rmdir /s /q "%DIST%"
mkdir "%DIST%"
copy /y "target\release\mctrans-ocr-helper.exe" "%DIST%\" >nul
copy /y "run.bat" "%DIST%\" >nul
copy /y "README.md" "%DIST%\" >nul

echo === nen ===
powershell -NoProfile -Command "Compress-Archive -Force -Path '%DIST%\*' -DestinationPath 'dist\mctrans-ocr-helper-windows-cuda.zip'"
if errorlevel 1 exit /b 1

echo.
echo Xong: dist\mctrans-ocr-helper-windows-cuda.zip
echo Dua len GitHub Releases cua repo helper, giu nguyen ten file.

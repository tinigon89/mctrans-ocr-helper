@echo off
rem Chay MC-Trans OCR helper. Trong file zip phat hanh, file exe nam CANH file nay.
rem Tu thu muc ma nguon thi build (neu can) roi chay.
setlocal
cd /d "%~dp0"
if exist ".tools\nasm-2.16.03\nasm.exe" set "PATH=%~dp0.tools\nasm-2.16.03;%PATH%"

if exist "%~dp0mctrans-ocr-helper.exe" (
  "%~dp0mctrans-ocr-helper.exe"
) else if exist "Cargo.toml" (
  cargo run --release
) else (
  echo [LOI] Khong thay mctrans-ocr-helper.exe canh file nay.
)

rem Giu cua so lai de con doc duoc tien do tai lan dau hoac loi luc khoi dong.
echo.
echo Helper da dung. Nhan phim bat ky de dong...
pause >nul

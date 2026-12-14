@echo off
rem Build (neu can) va chay ban thu koharu moi tren cong 7843.
setlocal
cd /d "%~dp0"
if exist ".tools\nasm-2.16.03\nasm.exe" set "PATH=%~dp0.tools\nasm-2.16.03;%PATH%"
where nasm >nul 2>nul
if errorlevel 1 (
  echo Khong tim thay NASM. Tai nasm-2.16.03-win64.zip tu https://www.nasm.us
  echo va giai nen vao "%~dp0.tools\" roi chay lai.
  exit /b 1
)
cargo run --release

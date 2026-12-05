@echo off
rem Builds LBM with Ninja. Usage: build-ninja.bat [Debug|Release]
rem Configures the build folder on first use, then builds. Ninja tracks header dependencies of .cu files,
rem which the Visual Studio generator does not.
setlocal

set CONFIG=%1
if "%CONFIG%"=="" set CONFIG=Release

set VS_ROOT=C:\Program Files\Microsoft Visual Studio\2022\Professional
set CUDA_ROOT=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1
set SFML_CMAKE_DIR=C:/Libraries/SFML-3.1.0/lib/cmake/SFML

set CMAKE_BIN=%VS_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe
set NINJA_BIN=%VS_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe
set BUILD_DIR=%~dp0build-ninja-%CONFIG%

rem Ninja runs the compiler directly, so the MSVC environment must be loaded.
call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1

if not exist "%BUILD_DIR%\build.ninja" (
    "%CMAKE_BIN%" -G Ninja -S "%~dp0." -B "%BUILD_DIR%" -DCMAKE_BUILD_TYPE=%CONFIG% -DCMAKE_MAKE_PROGRAM="%NINJA_BIN%" -DCMAKE_CUDA_COMPILER="%CUDA_ROOT%/bin/nvcc.exe" -DCMAKE_CUDA_ARCHITECTURES=75 -DSFML_DIR="%SFML_CMAKE_DIR%"
    if errorlevel 1 exit /b 1
)

"%NINJA_BIN%" -C "%BUILD_DIR%"
exit /b %ERRORLEVEL%

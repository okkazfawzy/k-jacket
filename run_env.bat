@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set PYTHONIOENCODING=utf-8
set CUDA_HOME=D:\poc\.venv\Lib\site-packages\nvidia\cu13
set NVCC_PREPEND_FLAGS=-DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING -DTHRUST_DISABLE_ABI_NAMESPACE -DTHRUST_IGNORE_ABI_NAMESPACE_ERROR -DCUB_DISABLE_NAMESPACE_MAGIC -DCUB_IGNORE_NAMESPACE_MAGIC_ERROR
set NVCC_APPEND_FLAGS=-std=c++20
set MAX_JOBS=1
set PATH=D:\poc\.venv\Scripts;%PATH%
cd /d D:\poc
D:\poc\.venv\Scripts\python.exe %*
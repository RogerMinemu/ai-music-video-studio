# Dot-source in PowerShell before any studio/ComfyUI/uv command:
#   . .\scripts\env.ps1
# Redirects every cache to the studio drive (caches are large; keep them off a small system drive).
$env:STUDIO_ROOT = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$c = Join-Path $env:STUDIO_ROOT ".cache"
$env:STUDIO_CACHE = $c

$env:UV_CACHE_DIR = "$c\uv"
$env:UV_PYTHON_INSTALL_DIR = "$c\python"
$env:UV_LINK_MODE = "hardlink"
$env:PIP_CACHE_DIR = "$c\pip"
$env:HF_HOME = "$c\huggingface"
$env:TORCH_HOME = "$c\torch"
$env:TRITON_CACHE_DIR = "$c\triton"
$env:TORCHINDUCTOR_CACHE_DIR = "$c\inductor"
$env:CUDA_CACHE_PATH = "$c\nv"
$env:NUMBA_CACHE_DIR = "$c\numba"
$env:MPLCONFIGDIR = "$c\matplotlib"
$env:XDG_CACHE_HOME = $c
$env:TMP = "$c\tmp"
$env:TEMP = "$c\tmp"
$env:PYTHONUTF8 = "1"

foreach ($d in @($env:UV_CACHE_DIR, $env:UV_PYTHON_INSTALL_DIR, $env:PIP_CACHE_DIR, $env:HF_HOME,
                 $env:TORCH_HOME, $env:TRITON_CACHE_DIR, $env:TORCHINDUCTOR_CACHE_DIR,
                 $env:CUDA_CACHE_PATH, $env:NUMBA_CACHE_DIR, $env:MPLCONFIGDIR, $env:TMP)) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

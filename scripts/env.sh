# Source this in Git Bash before any studio/ComfyUI/uv command:
#   source scripts/env.sh
# Redirects every cache to the studio drive. Model and compile caches are
# large (tens of GB); this keeps them off a small system drive.
STUDIO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -W 2>/dev/null || pwd)"
export STUDIO_ROOT
export STUDIO_CACHE="$STUDIO_ROOT/.cache"

export UV_CACHE_DIR="$STUDIO_CACHE/uv"
export UV_PYTHON_INSTALL_DIR="$STUDIO_CACHE/python"
export UV_LINK_MODE=hardlink
export PIP_CACHE_DIR="$STUDIO_CACHE/pip"
export HF_HOME="$STUDIO_CACHE/huggingface"
export TORCH_HOME="$STUDIO_CACHE/torch"
export TRITON_CACHE_DIR="$STUDIO_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$STUDIO_CACHE/inductor"
export CUDA_CACHE_PATH="$STUDIO_CACHE/nv"
export NUMBA_CACHE_DIR="$STUDIO_CACHE/numba"
export MPLCONFIGDIR="$STUDIO_CACHE/matplotlib"
export XDG_CACHE_HOME="$STUDIO_CACHE"
export TMP="$STUDIO_CACHE/tmp"
export TEMP="$STUDIO_CACHE/tmp"
export PYTHONUTF8=1

mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$PIP_CACHE_DIR" "$HF_HOME" \
  "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" \
  "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$TMP"

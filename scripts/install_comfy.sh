#!/usr/bin/env bash
# Reproducible install of the ComfyUI backend + studio CLI (Windows / Git Bash, RTX 50 Blackwell).
# Idempotent: re-running skips what is already in place. Keeps every cache inside the repo (see env.sh).
#   bash scripts/install_comfy.sh            # backend + studio venv
#   bash scripts/install_comfy.sh --models   # + core model weights (~121 GB; H3 is separate, see docs/LICENSING.md)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

COMFY_TAG="v0.47.0"                         # pinned 2026-12-06
TORCH="torch==2.14.1"                       # newest cu130 build (SageAttention has no cu132 wheel)
TORCH_INDEX="https://download.pytorch.org/whl/cu130"
TRITON="triton-windows<3.9"                 # -> 3.8.0.post29 (matches torch 2.14)
SAGE_WHL="https://github.com/woct0rdho/SageAttention/releases/download/v2.2.0-windows.post6/sageattention-2.2.0%2Bcu130torch2.10.0andhigher.post6-cp310-abi3-win_amd64.whl"
KJNODES_REF="8b9eba8"                       # kijai/ComfyUI-KJNodes  (Patch Sage Attention node)
VHS_REF="775ae69"                           # Kosinkadink/ComfyUI-VideoHelperSuite

command -v uv >/dev/null || { echo "install uv: winget install astral-sh.uv"; exit 1; }
command -v ffmpeg >/dev/null || { echo "install ffmpeg: winget install Gyan.FFmpeg"; exit 1; }
uv python install 3.12

# ---------------------------------------------------------------- ComfyUI
mkdir -p backends models
if [ ! -d backends/ComfyUI/.git ]; then
  git clone --filter=blob:none https://github.com/comfyanonymous/ComfyUI.git backends/ComfyUI
fi
git -C backends/ComfyUI fetch --tags -q
git -C backends/ComfyUI -c advice.detachedHead=false checkout -q "$COMFY_TAG"

PY=backends/ComfyUI/.venv/Scripts/python.exe
[ -f "$PY" ] || uv venv --python 3.12 backends/ComfyUI/.venv
uv pip install --python "$PY" "$TORCH" torchvision torchaudio --index-url "$TORCH_INDEX"
uv pip install --python "$PY" -r backends/ComfyUI/requirements.txt
uv pip install --python "$PY" "$TRITON" "$SAGE_WHL"
uv pip install --python "$PY" "pillow>=10.3.0" color-matcher matplotlib mss opencv-python-headless imageio-ffmpeg \
  "comfyui_manager==4.5"

clone_node () {  # repo ref
  local dir="backends/ComfyUI/custom_nodes/$(basename "$1")"
  [ -d "$dir/.git" ] || git clone -q --filter=blob:none "https://github.com/$1.git" "$dir"
  git -C "$dir" -c advice.detachedHead=false checkout -q "$2"
}
clone_node kijai/ComfyUI-KJNodes "$KJNODES_REF"
clone_node Kosinkadink/ComfyUI-VideoHelperSuite "$VHS_REF"

# Models live outside the backend (reinstall ComfyUI without re-downloading weights)
MODELS_DIR="$(cd models && pwd -W 2>/dev/null || pwd)"
cat > backends/ComfyUI/extra_model_paths.yaml <<EOF
studio:
  base_path: ${MODELS_DIR}
  is_default: true
  diffusion_models: diffusion_models
  checkpoints: checkpoints
  text_encoders: text_encoders
  clip: text_encoders
  vae: vae
  loras: loras
  clip_vision: clip_vision
  audio_encoders: audio_encoders
  model_patches: model_patches
  upscale_models: upscale_models
  latent_upscale_models: latent_upscale_models
  frame_interpolation: frame_interpolation
  controlnet: controlnet
EOF

# ---------------------------------------------------------------- studio CLI (audio/edit env: torch 2.11 pair)
uv sync --extra audio --extra edit --extra post --extra dev

"$PY" -c "import torch,sageattention;assert torch.cuda.is_available();print('comfy env OK', torch.__version__, torch.cuda.get_device_name())"
.venv/Scripts/python.exe -m studio.cli doctor || true

if [ "${1:-}" = "--models" ]; then
  .venv/Scripts/python.exe -m studio.cli models install --group core
fi
echo "Done. Start backend: .venv/Scripts/studio comfy start"

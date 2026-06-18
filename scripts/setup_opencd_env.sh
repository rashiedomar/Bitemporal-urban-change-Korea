#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-opencd310}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENCD_ROOT="${OPENCD_ROOT:-$REPO_ROOT/external/open-cd}"

mkdir -p "$(dirname "$OPENCD_ROOT")"
if [[ ! -d "$OPENCD_ROOT/.git" ]]; then
  echo "[prep] clone Open-CD into: $OPENCD_ROOT"
  git clone https://github.com/likyoo/open-cd.git "$OPENCD_ROOT"
fi

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "[0/6] remove existing env: $ENV_NAME"
  conda env remove -y -n "$ENV_NAME"
fi

echo "[1/6] create env: $ENV_NAME"
conda create -y -n "$ENV_NAME" python=3.10

echo "[2/6] install base packaging pins"
conda run -n "$ENV_NAME" pip install --upgrade pip
conda run -n "$ENV_NAME" pip install "numpy<2" "setuptools<81" wheel packaging

echo "[3/6] install PyTorch cu121 (wheel-compatible with mmcv 2.1.0)"
conda run -n "$ENV_NAME" pip install \
  torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
  --index-url https://download.pytorch.org/whl/cu121

echo "[4/6] install OpenMMLab core packages"
conda run -n "$ENV_NAME" pip install -U openmim
conda run -n "$ENV_NAME" mim install mmengine==0.10.4
conda run -n "$ENV_NAME" mim install "mmcv==2.1.0"
conda run -n "$ENV_NAME" mim install "mmpretrain==1.2.0"
conda run -n "$ENV_NAME" pip install "mmsegmentation==1.2.2"
conda run -n "$ENV_NAME" pip install "mmdet==3.3.0"

echo "[5/6] install Open-CD runtime deps"
conda run -n "$ENV_NAME" pip install -r "$OPENCD_ROOT/requirements/runtime.txt"
conda run -n "$ENV_NAME" pip install ftfy regex

echo "[6/6] editable install Open-CD"
conda run -n "$ENV_NAME" bash -lc "cd '$OPENCD_ROOT' && pip install -e ."
conda run -n "$ENV_NAME" pip install "numpy<2"

echo "Done. Test with:"
echo "conda run -n $ENV_NAME python -c \"import mmcv, mmseg, mmengine, opencd; from mmcv.ops import point_sample; print(mmcv.__version__, mmseg.__version__, mmengine.__version__)\""

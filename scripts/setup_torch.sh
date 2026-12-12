#!/bin/bash
# Run once from the unpacked pilot on Torch.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"
if ! command -v uv >/dev/null; then
  python3 -m pip install --target "$PWD/.tools" uv
  export PATH="$PWD/.tools/bin:$PATH"
fi
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 --managed-python .venv
fi
uv pip install --python .venv/bin/python numpy==1.26.4 scipy==1.17.1 pandas==2.2.3 scikit-learn==1.6.1 gymnasium==0.29.1
PYTHONPATH=src .venv/bin/python -c 'import connectome.latent, connectome.rl'
.venv/bin/python scripts/run_pipeline.py --help

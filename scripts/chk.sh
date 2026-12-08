/data/weiruiyang2024/starmind/.venv/bin/python - <<'PY'
import sys
print("正在使用的 Python：", sys.executable)

import torch
print("PyTorch 版本：", torch.__version__)
print("PyTorch 对应的 CUDA 版本：", torch.version.cuda)
print("能否使用 GPU：", torch.cuda.is_available())
print("能识别的 GPU 数量：", torch.cuda.device_count())

import triton
print("Triton 版本：", triton.__version__)
PY

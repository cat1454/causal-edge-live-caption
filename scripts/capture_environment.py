import importlib.metadata
import json
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
names = ['torch', 'torchvision', 'transformers', 'accelerate', 'bitsandbytes', 'numpy',
         'opencv-python', 'av', 'imageio-ffmpeg', 'huggingface-hub', 'hf-xet', 'safetensors', 'tokenizers',
         'ultralytics', 'lap', 'nvidia-ml-py', 'Pillow', 'psutil']
packages = {name: importlib.metadata.version(name) for name in names}
(ROOT / 'environment-packages.json').write_text(json.dumps({'python': platform.python_version(),
                       'platform': platform.platform(), 'packages': packages}, indent=2), encoding='utf-8')

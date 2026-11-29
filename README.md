# PFONet reimplementation — model and weights

This repository contains the reimplementation of PFONet used as a comparison
baseline in our manuscript, together with the weights used for that comparison.
It follows the architecture described in the paper and is not the authors'
original code.

Reference: S. Li, Y. Zhou, W. Ren, and W. Xiang, "PFONet: A Progressive
Feedback Optimization Network for Lightweight Single Image Dehazing,"
IEEE Transactions on Image Processing, vol. 32, pp. 6558–6569, 2023.

## Files

| File | Content |
|---|---|
| `model.py` | Network definition: `PFONet` and its submodules |
| `model_best.pth` | Trained weights, state dict only |
| `requirements.txt` | Dependencies |

## Usage

```python
import torch
from model import PFONet

model = PFONet(feedback_steps=1)
model.load_state_dict(torch.load("model_best.pth", map_location="cpu")["state_dict"])
model.eval()

with torch.no_grad():
    restored = model(hazy)   # hazy: float tensor [1, 3, H, W], RGB in [0, 1]
```

## Reference result

On SOTS-Outdoor this model with these weights gives **PSNR 28.03 dB and
SSIM 0.9600**, the values reported for PFONet in the comparison table of the
manuscript.

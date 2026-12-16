# Trained weights

`unet_best.pt` is the best-validation checkpoint of the plain 3D U-Net, the model behind the test results in the main README.

To load it, define `block` and `UNet3D` from Step 5 of `fault_segmentation.ipynb`, then run:

```python
import torch

model = UNet3D(16)
model.load_state_dict(torch.load("models/unet_best.pt", map_location="cpu"))
model.eval()
```

Input: a z-score normalised cube with depth as the last axis, shaped (batch, 1, 128, 128, 128). Apply a sigmoid to the output to get fault probabilities (threshold 0.5).

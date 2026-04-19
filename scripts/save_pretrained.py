import torch
from torchvision import models

m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
torch.save(m.state_dict(), "weights/efficientnet_b0_pretrained.pth")
print("Saved efficientnet_b0_pretrained.pth")
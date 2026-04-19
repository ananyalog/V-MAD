# run once
import torch
from torchvision.models import vit_b_16, ViT_B_16_Weights
m = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
torch.save(m.state_dict(), "weights/vit_b16_pretrained.pth")
print("done")
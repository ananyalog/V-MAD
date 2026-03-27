import torch
import torch.nn as nn
from torchvision import models


def get_backbone(name: str) -> tuple[nn.Module, int]:
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        for param in m.parameters():
            param.requires_grad = False
        dim = m.fc.in_features
        m.fc = nn.Identity()
        return m, dim

    if name == "efficientnet":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # freeze all layers first
        for param in m.parameters():
            param.requires_grad = False
        # unfreeze last 2 blocks
        for param in m.features[-2:].parameters():
            param.requires_grad = True
        dim = m.classifier[1].in_features
        m.classifier = nn.Identity()
        return m, dim

    if name == "vit":
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        for param in m.parameters():
            param.requires_grad = False
        dim = m.heads.head.in_features
        m.heads = nn.Identity()
        return m, dim

    raise ValueError(f"Unknown backbone: {name}. Choose resnet50, efficientnet, or vit.")


class VMADModel(nn.Module):
    def __init__(self, backbone_name: str = "resnet50", n_frames: int = 8):
        super().__init__()
        self.backbone, feat_dim = get_backbone(backbone_name)
        self.n_frames = n_frames

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=8,
            batch_first=True,
        )

        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, doc: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        B, N, C, H, W = frames.shape
        doc_feat    = self.encode(doc).unsqueeze(1)
        frame_feats = self.encode(frames.view(B * N, C, H, W)).view(B, N, -1)
        attn_out, _ = self.cross_attn(query=doc_feat, key=frame_feats, value=frame_feats)
        return self.classifier(attn_out.squeeze(1))


if __name__ == "__main__":
    for backbone in ["resnet50", "efficientnet", "vit"]:
        model  = VMADModel(backbone_name=backbone)
        doc    = torch.randn(2, 3, 224, 224)
        frames = torch.randn(2, 8, 3, 224, 224)
        logits = model(doc, frames)
        print(f"{backbone:15s} → output shape: {logits.shape}")
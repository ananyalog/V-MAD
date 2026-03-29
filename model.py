import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from utils import get_all_cropped_frames


TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

N_FRAMES = 8



def get_backbone():
    m = models.efficientnet_b0(weights=None)
    pretrained_path = Path(__file__).parent / "weights" / "efficientnet_b0_pretrained.pth"    
    m.load_state_dict(torch.load(pretrained_path, map_location="cpu"))
    for param in m.parameters():
        param.requires_grad = False
    # unfreeze last 4 blocks instead of 2
    for param in m.features[-4:].parameters():
        param.requires_grad = True
    feat_dim = m.classifier[1].in_features
    m.classifier = nn.Identity()
    return m, feat_dim


class VMADNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone, feat_dim = get_backbone()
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

    def encode(self, x):
        return self.backbone(x)

    def forward(self, doc, frames):
        B, N, C, H, W = frames.shape
        doc_feat    = self.encode(doc).unsqueeze(1)
        frame_feats = self.encode(frames.view(B * N, C, H, W)).view(B, N, -1)
        attn_out, _ = self.cross_attn(query=doc_feat, key=frame_feats, value=frame_feats)
        return self.classifier(attn_out.squeeze(1))


class Model:
    def __init__(self) -> None:
        os.environ["TORCH_HOME"] = "/tmp"
        self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net     = VMADNet().to(self.device)
        weights_path = Path(__file__).parent / "vmad_efficientnet_fold2_best.pth"
        self.net.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.net.eval()

    def predict(self, document_image_path: Path, video_root: Path) -> float:
        # load doc
        doc_tensor = TRANSFORM(Image.open(document_image_path).convert("RGB"))
        doc_tensor = doc_tensor.unsqueeze(0).to(self.device)  # (1, C, H, W)

        # load frames
        frame_paths = get_all_cropped_frames(video_root)
        if not frame_paths:
            return 0.5  # uncertain if no frames

        # uniform sample N_FRAMES
        if len(frame_paths) > N_FRAMES:
            indices     = np.linspace(0, len(frame_paths) - 1, N_FRAMES, dtype=int)
            frame_paths = [frame_paths[i] for i in indices]

        frames = [TRANSFORM(Image.open(fp).convert("RGB")) for fp in frame_paths]
        while len(frames) < N_FRAMES:
            frames.append(torch.zeros(3, 224, 224))

        frames_tensor = torch.stack(frames).unsqueeze(0).to(self.device)  # (1, N, C, H, W)

        with torch.no_grad():
            logits = self.net(doc_tensor, frames_tensor)
            score  = torch.softmax(logits, dim=1)[0, 1].item()

        return score

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from utils import get_all_cropped_frames


NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    NORM,
])

TTA_TRANSFORMS = [
    # original
    transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORM]),
    # horizontal flip
    transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), NORM]),
    # brightness up
    transforms.Compose([transforms.Resize((224, 224)), transforms.ColorJitter(brightness=(1.2, 1.2)), transforms.ToTensor(), NORM]),
    # brightness down
    transforms.Compose([transforms.Resize((224, 224)), transforms.ColorJitter(brightness=(0.8, 0.8)), transforms.ToTensor(), NORM]),
    # contrast up
    transforms.Compose([transforms.Resize((224, 224)), transforms.ColorJitter(contrast=(1.2, 1.2)), transforms.ToTensor(), NORM]),
]

N_FRAMES = 8



def get_backbone():
    m = models.efficientnet_b0(weights=None)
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


# (filename, weight) — FL models upweighted 2x to improve S detection
FOLD_WEIGHTS = [
    ("vmad_ce_fold1.pth", 1.0),
    ("vmad_ce_fold2.pth", 1.0),
    ("vmad_ce_fold3.pth", 1.0),
    ("vmad_ce_fold4.pth", 1.0),
    ("vmad_ce_fold5.pth", 1.0),
    ("vmad_fl_fold1.pth", 2.0),
    ("vmad_fl_fold2.pth", 2.0),
    ("vmad_fl_fold3.pth", 2.0),
    ("vmad_fl_fold4.pth", 2.0),
]


class Model:
    def __init__(self) -> None:
        os.environ["TORCH_HOME"] = "/tmp"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.nets = []
        self.weights = []
        for fname, w in FOLD_WEIGHTS:
            net = VMADNet().to(self.device)
            weights_path = Path(__file__).parent / fname
            net.load_state_dict(torch.load(weights_path, map_location=self.device, weights_only=False))
            net.eval()
            self.nets.append(net)
            self.weights.append(w)

    def predict(self, document_image_path: Path, video_root: Path) -> float:
        # load frames once
        frame_paths = get_all_cropped_frames(video_root)
        if not frame_paths:
            return 0.5

        if len(frame_paths) > N_FRAMES:
            indices     = np.linspace(0, len(frame_paths) - 1, N_FRAMES, dtype=int)
            frame_paths = [frame_paths[i] for i in indices]

        doc_img    = Image.open(document_image_path).convert("RGB")
        frame_imgs = [Image.open(fp).convert("RGB") for fp in frame_paths]

        with torch.no_grad():
            scores, score_weights = [], []
            for t in TTA_TRANSFORMS:
                doc_tensor = t(doc_img).unsqueeze(0).to(self.device)

                frames = [t(img) for img in frame_imgs]
                while len(frames) < N_FRAMES:
                    frames.append(torch.zeros(3, 224, 224))
                frames_tensor = torch.stack(frames).unsqueeze(0).to(self.device)

                for net, w in zip(self.nets, self.weights):
                    logits = net(doc_tensor, frames_tensor)
                    scores.append(torch.softmax(logits, dim=1)[0, 1].item())
                    score_weights.append(w)

        scores = np.array(scores)
        score_weights = np.array(score_weights)
        return float(np.average(scores, weights=score_weights))

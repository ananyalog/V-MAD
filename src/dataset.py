import torch
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset, ConcatDataset
from torchvision import transforms

from src.parse_attempts import parse_attempt
from src.ofiq_filter import sample_frames


DOC_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

FRAME_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class VMADDataset(Dataset):
    def __init__(self, attempts_path, root, n_frames=8, doc_transform=DOC_TRANSFORM, frame_transform=FRAME_TRANSFORM):
        self.df              = parse_attempt(attempts_path)
        self.root            = Path(root)
        self.n_frames        = n_frames
        self.doc_transform   = doc_transform
        self.frame_transform = frame_transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        doc_tensor  = self.doc_transform(Image.open(self.root / row["doc_path"]).convert("RGB"))

        frame_paths = sample_frames(row["video_path"], root=self.root, n=self.n_frames)
        frames      = [self.frame_transform(Image.open(fp).convert("RGB")) for fp in frame_paths]

        # if no frames at all, fill with zeros
        placeholder = torch.zeros(3, 224, 224)
        while len(frames) < self.n_frames:
            frames.append(placeholder)

        return {
            "doc":           doc_tensor,
            "frames":        torch.stack(frames),
            "label":         torch.tensor(row["label"], dtype=torch.long),
            "attack_type":   row["attack_type"],
            "doc_subject":   row["doc_subject"],
            "video_subject": row["video_subject"],
            "video_id":      row["video_id"],
        }


def combined_dataset(n_frames=8):
    r4 = VMADDataset(
        attempts_path="datasets/VAMONOT_R_4_train/VAMONOT_R_attempts.txt",
        root="datasets/VAMONOT_R_4_train",
        n_frames=n_frames,
    )
    s2 = VMADDataset(
        attempts_path="datasets/VAMONOT_S_2_train/VAMONOT_S_attempts.txt",
        root="datasets/VAMONOT_S_2_train",
        n_frames=n_frames,
    )
    return ConcatDataset([r4, s2])


if __name__ == "__main__":
    dataset = combined_dataset()
    print(f"Total samples : {len(dataset)}")
    s = dataset[0]
    print(f"doc shape     : {s['doc'].shape}")
    print(f"frames shape  : {s['frames'].shape}")
    print(f"label         : {s['label']}")
    print(f"attack type   : {s['attack_type']}")
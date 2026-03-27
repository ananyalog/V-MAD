import torch
import pandas as pd
from PIL import Image
from pathlib import Path
from torchvision import transforms

from model import VMADModel
from parse_attempts import parse_attempt
from ofiq_filter import sample_frames

# --- config ---
BACKBONE = "efficientnet"
N_FRAMES = 8
WEIGHTS  = Path(__file__).parent / "vmad_efficientnet_fold1_best.pth"

# --- Codabench paths ---
INPUT_DIR  = Path("/app/input")
OUTPUT_DIR = Path("/app/input/res")

FRAME_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

DOC_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_model(device):
    model = VMADModel(backbone_name=BACKBONE, n_frames=N_FRAMES)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device))
    model.eval()
    model.to(device)
    return model


def run_predictions(attempts_path, root, output_path):
    device = torch.device("cpu")  # Codabench likely has no MPS
    model  = load_model(device)
    df     = parse_attempt(attempts_path)
    root   = Path(root)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    with torch.no_grad():
        for idx, row in df.iterrows():
            doc_img    = Image.open(root / row["doc_path"]).convert("RGB")
            doc_tensor = DOC_TRANSFORM(doc_img).unsqueeze(0).to(device)

            frame_paths   = sample_frames(row["video_path"], root=root, n=N_FRAMES)
            frames        = [FRAME_TRANSFORM(Image.open(fp).convert("RGB")) for fp in frame_paths]
            placeholder   = torch.zeros(3, 224, 224)
            while len(frames) < N_FRAMES:
                frames.append(placeholder)

            frames_tensor = torch.stack(frames).unsqueeze(0).to(device)
            logits        = model(doc_tensor, frames_tensor)
            score         = torch.softmax(logits, dim=1)[0, 1].item()

            lines.append(f"{row['doc_path']}\t{row['video_path']}\t{score:.6f}")
            print(f"[{idx+1}/{len(df)}] {row['doc_path']} | score {score:.4f}")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    # try both datasets
    for dataset_name, folder in [("R", "VAMONOT_R_4_train"), ("S", "VAMONOT_S_2_train")]:
        attempts = INPUT_DIR / folder / f"VAMONOT_{dataset_name}_attempts.txt"
        root     = INPUT_DIR / folder
        output   = OUTPUT_DIR / f"VAMONOT_{dataset_name}_predictions.txt"

        if attempts.exists():
            print(f"\nRunning on {dataset_name} dataset...")
            run_predictions(attempts, root, output)
        else:
            print(f"No attempts file found for {dataset_name} dataset, skipping.")
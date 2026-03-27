from pathlib import Path
from src.parse_attempts import parse_attempt


def get_frames(video_path: str, root: str | Path, subfolder: str = "face_detection") -> list[Path]:
    folder = Path(root) / video_path / subfolder
    if not folder.exists():
        return []
    return sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))


if __name__ == "__main__":
    root = "datasets/VAMONOT_R_4_train"
    df   = parse_attempt(f"{root}/VAMONOT_R_attempts.txt")

    sample_video = df["video_path"].iloc[0]
    for sub in ["face_detection", "frames"]:
        frames = get_frames(sample_video, root=root, subfolder=sub)
        print(f"{sub:20s} → {len(frames)} frames,  e.g. {frames[0].name if frames else 'MISSING'}")
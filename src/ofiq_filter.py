import numpy as np
import pandas as pd
from pathlib import Path

from src.parse_attempts import parse_attempt
from src.resolve_frames import get_frames

N_FRAMES = 8
OFIQ_MIN = 40.0


def parse_ofiq(ofiq_path: Path) -> float | None:
    try:
        df = pd.read_csv(ofiq_path)
        row = df[df["quality_measure"] == "UNIFIED_QUALITY_SCORE"]
        if not row.empty:
            return float(row["scalar_score"].values[0])
    except Exception:
        pass
    return None


def get_frames_with_quality(video_path: str, root: str | Path) -> list[tuple[Path, float]]:
    frames   = get_frames(video_path, root=root)
    ofiq_dir = Path(root) / video_path / "ofiq"

    ofiq_scores: dict[str, float] = {}
    if ofiq_dir.exists():
        for ofiq_file in ofiq_dir.glob("*-OFIQ.txt"):
            frm   = ofiq_file.stem.split("-FRM")[-1].split("-")[0]
            score = parse_ofiq(ofiq_file)
            if score is not None:
                ofiq_scores[frm] = score

    result = []
    for fp in frames:
        frm   = fp.stem.split("-FRM")[-1].split("-")[0]
        score = ofiq_scores.get(frm, 100.0)
        if score >= OFIQ_MIN:
            result.append((fp, score))

    return result


def sample_frames(video_path: str, root: str | Path, n: int = N_FRAMES) -> list[Path]:
    pairs = get_frames_with_quality(video_path, root=root)
    if not pairs:
        return []
    frames = [p for p, _ in pairs]
    if len(frames) <= n:
        return frames
    indices = np.linspace(0, len(frames) - 1, n, dtype=int)
    return [frames[i] for i in indices]


if __name__ == "__main__":
    root = "datasets/VAMONOT_R_4_train"
    df   = parse_attempt(f"{root}/VAMONOT_R_attempts.txt")

    for video_path in df["video_path"].unique()[:3]:
        pairs   = get_frames_with_quality(video_path, root=root)
        sampled = sample_frames(video_path, root=root)
        scores  = [s for _, s in pairs]
        print(f"{video_path}")
        print(f"  after OFIQ filter : {len(pairs)} frames  (min {min(scores):.1f}, max {max(scores):.1f})")
        print(f"  sampled           : {len(sampled)} frames")
        print()
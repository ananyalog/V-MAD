from ofiq_filter import get_frames_with_quality
from parse_attempts import parse_attempt

root = "datasets/VAMONOT_S_2_train"
df   = parse_attempt(f"{root}/VAMONOT_S_attempts.txt")

for video_path in df["video_path"].unique():
    pairs = get_frames_with_quality(video_path, root=root)
    if len(pairs) == 0:
        print(f"EMPTY: {video_path}")
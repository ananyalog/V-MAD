"""
Run this before committing a new submission.
It updates model.py and the workflow with the correct weights paths.

Usage:
    python prepare_submission.py --weights vmad_efficientnet_fold2_best.pth --pretrained efficientnet_b0_pretrained.pth
"""

import re
import argparse
from pathlib import Path

def update_model(weights: str, pretrained: str):
    path = Path("model.py")
    text = path.read_text()

    text = re.sub(
        r'weights_path\s*=\s*Path\(__file__\)\.parent\s*/\s*".*?"',
        f'weights_path     = Path(__file__).parent / "{weights}"',
        text
    )
    text = re.sub(
        r'pretrained_path\s*=\s*Path\(__file__\)\.parent\s*/\s*".*?"',
        f'pretrained_path  = Path(__file__).parent / "{pretrained}"',
        text
    )

    path.write_text(text)
    print(f"model.py updated → weights: {weights}, pretrained: {pretrained}")

def update_workflow(weights: str, pretrained: str):
    path = Path(".github/workflows/build_submission.yaml")
    text = path.read_text()

    text = re.sub(
        r"cp weights/vmad_\S+\.pth submission_build/",
        f"cp weights/{weights} submission_build/",
        text
    )
    text = re.sub(
        r"cp weights/efficientnet_\S+\.pth submission_build/",
        f"cp weights/{pretrained} submission_build/",
        text
    )

    path.write_text(text)
    print(f"workflow updated → weights: {weights}, pretrained: {pretrained}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",    required=True, help="e.g. vmad_efficientnet_fold2_best.pth")
    parser.add_argument("--pretrained", required=True, help="e.g. efficientnet_b0_pretrained.pth")
    args = parser.parse_args()

    update_model(args.weights, args.pretrained)
    update_workflow(args.weights, args.pretrained)
    print("\nDone. Now commit and PR to main.")
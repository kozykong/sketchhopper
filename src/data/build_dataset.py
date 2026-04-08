"""
Step 4 of the dataset pipeline.

Walks the processed and augmented dataset directories, pairs each point
cloud with its CadQuery code, and writes a single train_dataset.json
manifest in the format expected by `src/train.py`.
"""

import argparse
import json
from pathlib import Path


DEFAULT_PROMPT = (
    "Generate parametric CadQuery code for the 3D shape described by the "
    "given point cloud. Make sure to include parameters for key dimensions."
)


def collect_pairs(root: Path, prompt: str) -> list:
    """Find all (point_cloud, code) pairs under a dataset root."""
    pairs = []
    for model_dir in sorted(root.iterdir()):
        if not model_dir.is_dir():
            continue

        code_path = model_dir / "code.py"
        if not code_path.exists():
            continue

        pc_candidates = list(model_dir.glob("*_pointcloud.npy"))
        if not pc_candidates:
            continue
        pc_path = pc_candidates[0]

        with open(code_path, "r") as f:
            code = f.read()

        pairs.append({
            "point_cloud_path": str(pc_path),
            "conversation": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": code},
            ],
        })
    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build training manifest")
    parser.add_argument("--processed-dir", default="dataset/processed")
    parser.add_argument("--augmented-dir", default="dataset/augmented")
    parser.add_argument("--output", default="train_dataset.json")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entries = []
    for root in [Path(args.processed_dir), Path(args.augmented_dir)]:
        if root.exists():
            found = collect_pairs(root, args.prompt)
            print(f"  {root}: {len(found)} pairs")
            entries.extend(found)
        else:
            print(f"  {root}: not found, skipping")

    with open(args.output, "w") as f:
        json.dump(entries, f, indent=2)
    print(f"\nWrote {len(entries)} entries to {args.output}")


if __name__ == "__main__":
    main()

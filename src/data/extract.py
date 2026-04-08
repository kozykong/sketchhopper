"""
Step 1 of the dataset pipeline.

Extracts CadQuery code cells from a Jupyter notebook into individual .py
files for downstream processing.
"""

import argparse
import json
import os
from pathlib import Path


def extract_cadquery_examples(notebook_path: str, output_dir: str) -> list:
    """Extract code cells that look like CadQuery models."""
    os.makedirs(output_dir, exist_ok=True)

    with open(notebook_path, "r") as f:
        notebook = json.load(f)

    examples = []
    for i, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue

        source = "".join(cell.get("source", []))
        if len(source.strip()) < 20:
            continue

        if "cadquery" in source.lower() or "cq." in source or "Workplane" in source:
            examples.append({"id": i, "code": source, "cell_index": i})

            output_path = Path(output_dir) / f"example_{i:03d}.py"
            with open(output_path, "w") as f:
                f.write(source)
            print(f"  extracted example_{i:03d} ({len(source)} chars)")

    metadata = {
        "total_examples": len(examples),
        "source_notebook": notebook_path,
        "examples": [{"id": ex["id"], "length": len(ex["code"])} for ex in examples],
    }
    with open(Path(output_dir) / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nExtracted {len(examples)} examples to {output_dir}")
    return examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract CadQuery cells from a notebook")
    parser.add_argument("notebook", help="Path to source .ipynb")
    parser.add_argument("--output-dir", default="dataset/raw_code")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extract_cadquery_examples(args.notebook, args.output_dir)

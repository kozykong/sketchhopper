"""
Step 3 of the dataset pipeline.

For each processed base model, produce N augmented variants by randomly
scaling extracted numeric parameters within a bounded range, re-executing
each variant, and saving the new (point cloud, code) pair.
"""

import argparse
import json
import os
import random
import re
import tempfile
from pathlib import Path

import numpy as np


# ---- code utilities --------------------------------------------------------

def clean_jupyter_code(code_str: str) -> str:
    code_str = re.sub(r"from jupyter_cadquery import.*?\n", "", code_str)
    code_str = re.sub(r"import jupyter_cadquery.*?\n", "", code_str)
    code_str = re.sub(r"show\([^)]*\)", "", code_str)
    code_str = re.sub(r"display\([^)]*\)", "", code_str)

    if re.search(r"\bmath\.(pi|sin|cos|tan|sqrt)", code_str) and "import math" not in code_str:
        code_str = "import math\n" + code_str
    if re.search(r"\bnp\.", code_str) and "import numpy" not in code_str:
        code_str = "import numpy as np\n" + code_str
    if "import cadquery" not in code_str:
        code_str = "import cadquery as cq\n" + code_str
    return code_str


def extract_parameters(code: str) -> dict:
    """Find named numeric parameters that look like real design dimensions."""
    params = {}
    pattern = r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([0-9.]+)"
    for match in re.finditer(pattern, code):
        var_name = match.group(1)
        value = float(match.group(2))
        if var_name in {"i", "j", "k", "x", "y", "z", "idx", "n", "m"}:
            continue
        if value < 0.01 or value > 10000:
            continue
        params[var_name] = value
    return params


def _round(original: float, new: float) -> float:
    if original >= 10:
        return round(new, 1)
    if original >= 1:
        return round(new, 2)
    return round(new, 3)


def create_variations(base_code: str, params: dict,
                      num_variations: int = 10,
                      variation_range: tuple = (0.7, 1.3)) -> list:
    """Generate code variants by scaling a random subset of parameters."""
    if not params:
        return create_direct_numeric_variations(base_code, num_variations, variation_range)

    variations = []
    for i in range(num_variations):
        varied_code = base_code
        info = {"variation_id": i, "parameters": {}}

        params_to_vary = random.sample(
            list(params.keys()),
            k=random.randint(max(1, len(params) // 2), len(params)),
        )

        for param_name in params_to_vary:
            original = params[param_name]
            factor = random.uniform(*variation_range)
            new_value = _round(original, original * factor)

            pattern = rf"\b{param_name}\s*=\s*{re.escape(str(original))}\b"
            varied_code = re.sub(pattern, f"{param_name} = {new_value}", varied_code)

            info["parameters"][param_name] = {
                "original": original, "new": new_value, "factor": factor,
            }

        variations.append((varied_code, info))
    return variations


def create_direct_numeric_variations(code: str, num_variations: int,
                                     variation_range: tuple) -> list:
    """Fallback: directly perturb numeric literals when no named params are found."""
    variations = []
    numbers = [
        (m.group(1), m.start(), m.end())
        for m in re.finditer(r"\b(\d+\.?\d*)\b", code)
    ]

    for i in range(num_variations):
        varied_code = code
        info = {"variation_id": i, "direct_numeric": True, "changes": []}

        for num_str, start, end in reversed(numbers):
            original = float(num_str)
            if original < 0.01 or original > 10000:
                continue
            if random.random() >= 0.5:
                continue

            factor = random.uniform(*variation_range)
            new_value = _round(original, original * factor)
            varied_code = varied_code[:start] + str(new_value) + varied_code[end:]
            info["changes"].append({
                "position": start, "original": original, "new": new_value,
            })

        if info["changes"]:
            variations.append((varied_code, info))
    return variations


# ---- execution -------------------------------------------------------------

def execute_and_generate_pointcloud(code: str, num_points: int = 4096):
    try:
        code = clean_jupyter_code(code)
        namespace = {}
        exec(code, namespace)

        import cadquery as cq
        cq_obj = None
        for var_name in ["result", "c", "model", "part", "p", "obj"]:
            if var_name in namespace and hasattr(namespace[var_name], "val"):
                cq_obj = namespace[var_name]
                break
        if cq_obj is None:
            for value in namespace.values():
                if isinstance(value, cq.Workplane):
                    cq_obj = value
                    break
        if cq_obj is None:
            return None, None

        from cadquery import exporters
        with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as tmp:
            stl_path = tmp.name
            exporters.export(cq_obj, stl_path)

        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(stl_path)
        if not mesh.has_triangles():
            os.unlink(stl_path)
            return None, None
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()

        pcd = mesh.sample_points_uniformly(number_of_points=num_points)
        return np.asarray(pcd.points), stl_path

    except Exception as e:
        print(f"    [error] {str(e)[:60]}")
        return None, None


# ---- pipeline --------------------------------------------------------------

def augment_single_model(model_dir: Path, output_base_dir: Path,
                         num_variations: int = 10) -> int:
    model_name = model_dir.name
    code_path = model_dir / "code.py"
    if not code_path.exists():
        print(f"  [skip] no code.py in {model_name}")
        return 0

    print(f"\nAugmenting: {model_name}")
    with open(code_path, "r") as f:
        base_code = f.read()

    params = extract_parameters(base_code)
    print(f"  found {len(params)} parameters")

    variations = create_variations(base_code, params, num_variations=num_variations)
    print(f"  generated {len(variations)} code variations")

    successful = 0
    for i, (varied_code, info) in enumerate(variations):
        variation_name = f"{model_name}_var{i:02d}"
        variation_dir = output_base_dir / variation_name
        variation_dir.mkdir(parents=True, exist_ok=True)

        points, stl_path = execute_and_generate_pointcloud(varied_code)
        if points is None:
            continue

        with open(variation_dir / "code.py", "w") as f:
            f.write(varied_code)

        pointcloud_path = variation_dir / f"{variation_name}_pointcloud.npy"
        np.save(pointcloud_path, points)

        metadata = {
            "variation_name": variation_name,
            "base_model": model_name,
            "variation_id": i,
            "variation_info": info,
            "code_path": str(variation_dir / "code.py"),
            "pointcloud_path": str(pointcloud_path),
            "num_points": len(points),
        }
        with open(variation_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        if stl_path and os.path.exists(stl_path):
            os.unlink(stl_path)
        successful += 1

    print(f"  ok: {successful}/{len(variations)}")
    return successful


def augment_all_models(processed_dir: str, output_dir: str,
                       variations_per_model: int) -> dict:
    processed_path = Path(processed_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model_dirs = sorted([
        d for d in processed_path.iterdir()
        if d.is_dir() and (d / "code.py").exists()
    ])

    print(f"Base models: {len(model_dirs)}")
    print(f"Variations per model: {variations_per_model}")
    print(f"Target: {len(model_dirs) * variations_per_model}\n")

    total_successful = 0
    for model_dir in model_dirs:
        try:
            total_successful += augment_single_model(
                model_dir, output_path, num_variations=variations_per_model,
            )
        except Exception as e:
            print(f"  [fail] {model_dir.name}: {e}")

    summary = {
        "base_models": len(model_dirs),
        "variations_per_model": variations_per_model,
        "successful": total_successful,
        "total_training_examples": len(model_dirs) + total_successful,
    }
    with open(output_path / "augmentation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. {total_successful} augmented, "
          f"{summary['total_training_examples']} total examples")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Augment processed CadQuery models")
    parser.add_argument("--processed-dir", default="dataset/processed")
    parser.add_argument("--output-dir", default="dataset/augmented")
    parser.add_argument("--variations", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    augment_all_models(args.processed_dir, args.output_dir, args.variations)

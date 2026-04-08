"""
Step 2 of the dataset pipeline.

For each extracted CadQuery .py file:
  1. Cleans Jupyter-only code
  2. Executes the script and locates the resulting CadQuery object
  3. Exports an STL mesh
  4. Samples a point cloud (uniform surface sampling)
  5. Renders sketch-style views from multiple camera angles

Outputs are organized as one directory per source model under --output-dir.
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np


# ---- code cleanup ----------------------------------------------------------

def clean_jupyter_code(code_str: str) -> str:
    """Strip notebook-only calls and add common missing imports."""
    code_str = re.sub(r"from jupyter_cadquery import.*?\n", "", code_str)
    code_str = re.sub(r"import jupyter_cadquery.*?\n", "", code_str)
    code_str = re.sub(r"show\([^)]*\)", "", code_str)
    code_str = re.sub(r"display\([^)]*\)", "", code_str)
    code_str = re.sub(r"IPython\.display\..*?\n", "", code_str)

    if re.search(r"\bmath\.(pi|sin|cos|tan|sqrt)", code_str) and "import math" not in code_str:
        code_str = "import math\n" + code_str
    if re.search(r"\bnp\.", code_str) and "import numpy" not in code_str:
        code_str = "import numpy as np\n" + code_str
    if "import cadquery" not in code_str:
        code_str = "import cadquery as cq\n" + code_str

    return code_str


# ---- execution + export ----------------------------------------------------

def execute_cadquery_code(code_str: str, output_name: str = "model"):
    """Execute CadQuery code and return the resulting Workplane object."""
    try:
        code_str = clean_jupyter_code(code_str)
        namespace = {}
        exec(code_str, namespace)

        # Look for common result variable names first
        for var_name in ["result", "c", "model", "part", "p", "obj", "assembly", "body"]:
            if var_name in namespace:
                obj = namespace[var_name]
                if hasattr(obj, "val") or hasattr(obj, "objects"):
                    return obj

        # Fall back to scanning for any Workplane / Assembly object
        import cadquery as cq
        for value in namespace.values():
            if isinstance(value, (cq.Workplane, cq.Assembly)):
                return value

        print(f"  [warn] no CadQuery object found in {output_name}")
        return None

    except Exception as e:
        print(f"  [error] {output_name}: {e}")
        return None


def export_to_stl(cq_object, output_path: Path) -> bool:
    try:
        from cadquery import exporters
        exporters.export(cq_object, str(output_path))
        return True
    except Exception as e:
        print(f"  [error] STL export: {e}")
        return False


def mesh_to_pointcloud(stl_path: Path, num_points: int = 4096):
    """Uniformly sample a point cloud from an STL mesh."""
    try:
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(str(stl_path))
        if not mesh.has_triangles():
            return None
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        return mesh.sample_points_uniformly(number_of_points=num_points)
    except Exception as e:
        print(f"  [error] point cloud sampling: {e}")
        return None


# ---- sketch rendering ------------------------------------------------------

VIEWPOINTS = [
    (0, 0, "front"),
    (90, 0, "side"),
    (0, 90, "top"),
    (45, 30, "iso1"),
    (135, 30, "iso2"),
    (-45, 30, "iso3"),
    (225, 30, "iso4"),
]


def render_sketch_views(pcd, output_dir: Path, model_name: str) -> list:
    """Render multiple sketch-style projections of a point cloud."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        points = np.asarray(pcd.points)
        image_paths = []

        max_range = np.array([
            points[:, 0].max() - points[:, 0].min(),
            points[:, 1].max() - points[:, 1].min(),
            points[:, 2].max() - points[:, 2].min(),
        ]).max() / 2.0

        mid = points.mean(axis=0)

        for azim, elev, view_name in VIEWPOINTS:
            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(
                points[:, 0], points[:, 1], points[:, 2],
                c="black", marker=".", s=1, linewidths=0.5,
            )
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
            ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
            ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

            output_path = output_dir / f"{model_name}_view_{view_name}.png"
            plt.savefig(
                output_path,
                bbox_inches="tight",
                dpi=150,
                facecolor="white",
                edgecolor="none",
            )
            plt.close()
            image_paths.append(str(output_path))

        return image_paths

    except Exception as e:
        print(f"  [error] sketch rendering: {e}")
        return []


# ---- pipeline --------------------------------------------------------------

def process_single_model(code_path: Path, output_base_dir: Path):
    model_name = code_path.stem
    model_dir = output_base_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing: {model_name}")

    with open(code_path, "r") as f:
        original_code = f.read()
    cleaned_code = clean_jupyter_code(original_code)

    with open(model_dir / "code.py", "w") as f:
        f.write(cleaned_code)

    print("  executing CadQuery code")
    cq_obj = execute_cadquery_code(original_code, model_name)
    if cq_obj is None:
        return None

    print("  exporting STL")
    stl_path = model_dir / f"{model_name}.stl"
    if not export_to_stl(cq_obj, stl_path):
        return None

    print("  sampling point cloud")
    pcd = mesh_to_pointcloud(stl_path, num_points=4096)
    if pcd is None:
        return None

    import open3d as o3d
    o3d.io.write_point_cloud(str(model_dir / f"{model_name}.pcd"), pcd)
    points = np.asarray(pcd.points)
    np.save(model_dir / f"{model_name}_pointcloud.npy", points)

    print("  rendering sketch views")
    image_paths = render_sketch_views(pcd, model_dir, model_name)

    metadata = {
        "model_name": model_name,
        "code_path": str(code_path),
        "stl_path": str(stl_path),
        "pointcloud_path": str(model_dir / f"{model_name}_pointcloud.npy"),
        "num_points": len(points),
        "sketch_views": image_paths,
        "num_views": len(image_paths),
    }
    with open(model_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def process_all_models(input_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    code_files = sorted(Path(input_dir).glob("*.py"))
    print(f"Found {len(code_files)} CadQuery files in {input_dir}")

    results = []
    successful = 0
    errors = {}

    for code_file in code_files:
        try:
            metadata = process_single_model(code_file, Path(output_dir))
            if metadata:
                results.append(metadata)
                successful += 1
            else:
                errors[code_file.name] = "no CadQuery object"
        except Exception as e:
            print(f"  [fail] {code_file.name}: {e}")
            errors[code_file.name] = str(e)

    summary = {
        "total_models": len(code_files),
        "successful": successful,
        "failed": len(code_files) - successful,
        "success_rate": f"{successful / max(1, len(code_files)) * 100:.1f}%",
        "models": results,
        "errors": errors,
    }
    with open(Path(output_dir) / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nDone. {successful}/{len(code_files)} succeeded "
        f"({summary['success_rate']})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate 3D meshes / point clouds / sketches from CadQuery code")
    parser.add_argument("--input-dir", default="dataset/raw_code")
    parser.add_argument("--output-dir", default="dataset/processed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_all_models(args.input_dir, args.output_dir)

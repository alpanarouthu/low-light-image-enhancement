"""Generate academic-style comparison figures for the adaptive edge-aware LLIE method.

This script follows the proposed methodology from the report:
Input Image -> CLAHE -> Edge Detection -> Region Classification -> Adaptive Denoising
-> Image Reconstruction -> Enhanced Image
"""

import os
import tempfile
from pathlib import Path

import cv2

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "adaptive_llie_matplotlib"),
)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

from main import (
    apply_adaptive_edge_aware,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    CANNY_THRESH1,
    CANNY_THRESH2,
    BILATERAL_D,
    BILATERAL_SIGMA_COLOR,
    BILATERAL_SIGMA_SPACE,
)
import argparse
import json


def find_dataset_root(start_dir: Path) -> Path:
    """Locate the LOL dataset root by searching upward from the project directory."""
    for candidate in [start_dir, *start_dir.parents]:
        dataset_root = candidate / "lol_dataset" / "eval15"
        if dataset_root.exists():
            return candidate / "lol_dataset"

    raise FileNotFoundError("Could not find the LOL dataset. Expected a 'lol_dataset/eval15' directory.")


def load_image(image_path: Path):
    """Load an image from disk and ensure it exists."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")
    return image


def create_comparison_figure(low_image, clahe_image, adaptive_image, ground_truth_image, image_name: str, output_path: Path):
    """Create a 2x2 comparison figure and save it at high quality."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle(f"Adaptive Enhancement for {image_name}", fontsize=12)

    image_pairs = [
        (low_image, "Low-Light Input"),
        (clahe_image, "CLAHE Output"),
        (adaptive_image, "Adaptive Output"),
        (ground_truth_image, "Ground Truth"),
    ]

    for ax, (image, title) in zip(axes.flat, image_pairs):
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb_image)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    """Generate comparison figures for the requested LOL sample images."""
    parser = argparse.ArgumentParser(description="Generate comparison figures for sample images.")
    parser.add_argument("--images", type=str, default="111,493,748", help="Comma-separated image basenames (without extension) to create figures for")
    parser.add_argument("--clahe-clip", type=float, default=None)
    parser.add_argument("--clahe-grid", type=int, nargs=2, default=None)
    parser.add_argument("--canny-th1", type=int, default=None)
    parser.add_argument("--canny-th2", type=int, default=None)
    parser.add_argument("--bilateral-d", type=int, default=None)
    parser.add_argument("--bilateral-sigmac", type=int, default=None)
    parser.add_argument("--bilateral-sigmas", type=int, default=None)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    dataset_root = find_dataset_root(script_dir)
    low_dir = dataset_root / "eval15" / "low"
    high_dir = dataset_root / "eval15" / "high"

    output_dir = script_dir / "report_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    image_basenames = [x.strip() for x in args.images.split(',') if x.strip()]

    used_params = {
        "clahe_clip": args.clahe_clip if args.clahe_clip is not None else CLAHE_CLIP_LIMIT,
        "clahe_grid": tuple(args.clahe_grid) if args.clahe_grid is not None else CLAHE_TILE_GRID,
        "canny_t1": args.canny_th1 if args.canny_th1 is not None else CANNY_THRESH1,
        "canny_t2": args.canny_th2 if args.canny_th2 is not None else CANNY_THRESH2,
        "bilateral_d": args.bilateral_d if args.bilateral_d is not None else BILATERAL_D,
        "bilateral_sigmaColor": args.bilateral_sigmac if args.bilateral_sigmac is not None else BILATERAL_SIGMA_COLOR,
        "bilateral_sigmaSpace": args.bilateral_sigmas if args.bilateral_sigmas is not None else BILATERAL_SIGMA_SPACE,
    }

    print("Generating comparison figures for:", image_basenames)
    print("Using params:", used_params)

    for basename in image_basenames:
        image_name = f"{basename}.png"
        low_path = low_dir / image_name
        high_path = high_dir / image_name

        if not low_path.exists() or not high_path.exists():
            print(f"Skipping missing pair: {image_name}")
            continue

        low_image = load_image(low_path)
        high_image = load_image(high_path)

        # Load per-image overrides if available
        per_image_file = script_dir / "per_image_params.json"
        per_image_params = {}
        if per_image_file.exists():
            try:
                with open(per_image_file, "r") as f:
                    per_image_params = json.load(f)
            except Exception:
                per_image_params = {}

        # Start with the global/CLI-used params, then override with any per-image entries
        params = dict(used_params)
        if image_name in per_image_params:
            entry = per_image_params[image_name]
            # Accept both list and tuple for clahe grid
            if "clahe_grid" in entry:
                params["clahe_grid"] = tuple(entry["clahe_grid"])
            for k in ("clahe_clip", "canny_t1", "canny_t2", "bilateral_d", "bilateral_sigmaColor", "bilateral_sigmaSpace"):
                if k in entry:
                    params[k] = entry[k]

        print(f"Using params for {image_name}: {params}")
        # STEP 2: CLAHE Enhancement for visual comparison using selected params.
        lab_image = cv2.cvtColor(low_image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab_image)
        clahe = cv2.createCLAHE(clipLimit=params["clahe_clip"], tileGridSize=tuple(params["clahe_grid"]))
        clahe_l = clahe.apply(l_channel)
        clahe_lab = cv2.merge((clahe_l, a_channel, b_channel))
        clahe_image = cv2.cvtColor(clahe_lab, cv2.COLOR_LAB2BGR)

        adaptive_image = apply_adaptive_edge_aware(
            low_image,
            clahe_clip=params["clahe_clip"],
            clahe_tile=params["clahe_grid"],
            canny_t1=params["canny_t1"],
            canny_t2=params["canny_t2"],
            bilateral_d=params["bilateral_d"],
            bilateral_sigmaColor=params["bilateral_sigmaColor"],
            bilateral_sigmaSpace=params["bilateral_sigmaSpace"],
        )

        output_path = output_dir / f"comparison_{os.path.splitext(image_name)[0]}.png"
        create_comparison_figure(
            low_image,
            clahe_image,
            adaptive_image,
            high_image,
            image_name,
            output_path,
        )
        print(f"Saved comparison figure: {output_path}")


if __name__ == "__main__":
    main()

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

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


def find_dataset_root(start_dir: Path) -> Path:
    """Locate the LOL dataset root from the project directory."""
    for candidate in [start_dir, *start_dir.parents]:
        dataset_root = candidate / "lol_dataset" / "eval15"
        if dataset_root.exists():
            return candidate / "lol_dataset"

    raise FileNotFoundError("Could not find the LOL dataset directory.")


def load_image(image_path: Path):
    """Load an image and return it if it exists."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")
    return image


def main():
    """Evaluate the adaptive edge-aware method on all LOL images and report average PSNR/SSIM."""
    project_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Evaluate the adaptive LLIE method on a set of image pairs."
    )
    parser.add_argument(
        "--low-dir",
        type=Path,
        default=None,
        help="Directory containing low-light input images.",
    )
    parser.add_argument(
        "--high-dir",
        type=Path,
        default=None,
        help="Directory containing matching high-quality reference images.",
    )
    parser.add_argument(
        "--low-image",
        type=Path,
        default=None,
        help="Path to a single low-light input image.",
    )
    parser.add_argument(
        "--high-image",
        type=Path,
        default=None,
        help="Path to the matching single high-quality reference image.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "outputs" / "adaptive",
        help="Directory where enhanced images will be saved.",
    )
    # Tunable parameters (optional overrides)
    parser.add_argument("--clahe-clip", type=float, default=None, help="CLAHE clip limit")
    parser.add_argument("--clahe-grid", type=int, nargs=2, default=None, help="CLAHE tileGridSize (two ints)")
    parser.add_argument("--canny-th1", type=int, default=None, help="Canny threshold1")
    parser.add_argument("--canny-th2", type=int, default=None, help="Canny threshold2")
    parser.add_argument("--bilateral-d", type=int, default=None, help="Bilateral filter d")
    parser.add_argument("--bilateral-sigmac", type=int, default=None, help="Bilateral sigmaColor")
    parser.add_argument("--bilateral-sigmas", type=int, default=None, help="Bilateral sigmaSpace")
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.low_image or args.high_image:
        if not args.low_image or not args.high_image:
            raise ValueError(
                "Both --low-image and --high-image must be provided for single-pair evaluation."
            )
        image_pairs = [(args.low_image, args.high_image)]
    else:
        if args.low_dir and args.high_dir:
            low_dir = args.low_dir
            high_dir = args.high_dir
        else:
            dataset_root = find_dataset_root(project_dir)
            low_dir = dataset_root / "eval15" / "low"
            high_dir = dataset_root / "eval15" / "high"

        if not low_dir.exists() or not high_dir.exists():
            raise FileNotFoundError(
                f"Low/high directories not found: {low_dir}, {high_dir}"
            )

        image_pairs = []
        missing_high = []
        for image_name in sorted(os.listdir(low_dir)):
            if not image_name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            low_path = low_dir / image_name
            high_path = high_dir / image_name
            if high_path.exists():
                image_pairs.append((low_path, high_path))
            else:
                missing_high.append(image_name)

        low_names = {
            image_name
            for image_name in os.listdir(low_dir)
            if image_name.lower().endswith((".png", ".jpg", ".jpeg"))
        }
        missing_low = [
            image_name
            for image_name in sorted(os.listdir(high_dir))
            if image_name.lower().endswith((".png", ".jpg", ".jpeg"))
            and image_name not in low_names
        ]

        if missing_high:
            print(
                "Warning: missing reference image(s) in high directory: "
                + ", ".join(missing_high)
            )
        if missing_low:
            print(
                "Warning: missing low-light image(s) in low directory: "
                + ", ".join(missing_low)
            )

    psnr_values = []
    ssim_values = []

    # Report parameters used
    used_params = {
        "clahe_clip": args.clahe_clip if args.clahe_clip is not None else CLAHE_CLIP_LIMIT,
        "clahe_grid": tuple(args.clahe_grid) if args.clahe_grid is not None else CLAHE_TILE_GRID,
        "canny_t1": args.canny_th1 if args.canny_th1 is not None else CANNY_THRESH1,
        "canny_t2": args.canny_th2 if args.canny_th2 is not None else CANNY_THRESH2,
        "bilateral_d": args.bilateral_d if args.bilateral_d is not None else BILATERAL_D,
        "bilateral_sigmaColor": args.bilateral_sigmac if args.bilateral_sigmac is not None else BILATERAL_SIGMA_COLOR,
        "bilateral_sigmaSpace": args.bilateral_sigmas if args.bilateral_sigmas is not None else BILATERAL_SIGMA_SPACE,
    }

    print("Evaluation parameters:", used_params)

    for low_path, high_path in image_pairs:
        low_image = load_image(low_path)
        high_image = load_image(high_path)

        enhanced_image = apply_adaptive_edge_aware(
            low_image,
            clahe_clip=used_params["clahe_clip"],
            clahe_tile=used_params["clahe_grid"],
            canny_t1=used_params["canny_t1"],
            canny_t2=used_params["canny_t2"],
            bilateral_d=used_params["bilateral_d"],
            bilateral_sigmaColor=used_params["bilateral_sigmaColor"],
            bilateral_sigmaSpace=used_params["bilateral_sigmaSpace"],
        )
        output_path = output_dir / low_path.name
        cv2.imwrite(str(output_path), enhanced_image)

        high_gray = cv2.cvtColor(high_image, cv2.COLOR_BGR2GRAY)
        enhanced_gray = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2GRAY)

        psnr = peak_signal_noise_ratio(high_gray, enhanced_gray)
        ssim = structural_similarity(high_gray, enhanced_gray)

        psnr_values.append(psnr)
        ssim_values.append(ssim)

    if len(psnr_values) == 0:
        raise RuntimeError("No image pairs were processed.")

    average_psnr = float(np.mean(psnr_values))
    average_ssim = float(np.mean(ssim_values))

    print("=" * 60)
    print("Adaptive Edge-Aware LLIE Evaluation")
    print("=" * 60)
    print(f"Processed images: {len(psnr_values)}")
    print(f"Average PSNR: {average_psnr:.2f}")
    print(f"Average SSIM: {average_ssim:.4f}")
    print(f"Enhanced images saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

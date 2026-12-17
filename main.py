from pathlib import Path

import cv2
import numpy as np

# Default algorithmic parameters (tunable for evaluation)
# Updated to tuned values found by small grid-search (maximize SSIM/PSNR)
CLAHE_CLIP_LIMIT = 4.0
CLAHE_TILE_GRID = (8, 8)

CANNY_THRESH1 = 50
CANNY_THRESH2 = 150

BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 20
BILATERAL_SIGMA_SPACE = 20


def load_image(image_path):
    """Load an image from disk and raise an error if it is missing."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Unable to load image: {image_path}")
    return image


def find_input_image(images_dir):
    """Find a supported input image file inside the images folder."""
    supported_patterns = ["input.jpg", "input.jpeg", "input.png", "input.bmp", "input.tif", "input.tiff"]
    for pattern in supported_patterns:
        candidate = images_dir / pattern
        if candidate.exists():
            return candidate   

    raise FileNotFoundError(
        f"No supported input image found in {images_dir}. "
        "Place a file named input.jpg, input.png, or input.tiff there."
    )


def apply_adaptive_edge_aware(
    image_bgr,
    clahe_clip: float = CLAHE_CLIP_LIMIT,
    clahe_tile: tuple = CLAHE_TILE_GRID,
    canny_t1: int = CANNY_THRESH1,
    canny_t2: int = CANNY_THRESH2,
    bilateral_d: int = BILATERAL_D,
    bilateral_sigmaColor: int = BILATERAL_SIGMA_COLOR,
    bilateral_sigmaSpace: int = BILATERAL_SIGMA_SPACE,
):
    """Apply the proposed adaptive edge-aware LLIE methodology.

    Parameters are tunable but the pipeline remains identical to the report:
    CLAHE -> Canny -> Region classification -> adaptive bilateral denoising -> reconstruction
    """
    # STEP 1: Image Acquisition
    # The low-light image is provided as an input to the pipeline.

    # STEP 2: CLAHE Contrast Enhancement
    # Convert the image into LAB color space and enhance the luminance channel using CLAHE.
    lab_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_image)

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=tuple(clahe_tile))
    clahe_l = clahe.apply(l_channel)

    # STEP 3: Edge Detection using Canny
    # Detect important structural edges from the enhanced luminance.
    edges = cv2.Canny(clahe_l, canny_t1, canny_t2)

    # STEP 4: Region Classification
    # Build a binary mask separating edge regions from smooth regions.
    edge_mask = edges == 255

    # STEP 5: Adaptive Edge-Aware Denoising
    # Apply stronger denoising on smooth regions while preserving edges.
    smooth_filtered = cv2.bilateralFilter(
        clahe_l,
        d=bilateral_d,
        sigmaColor=bilateral_sigmaColor,
        sigmaSpace=bilateral_sigmaSpace,
    )
    edge_preserved = clahe_l.copy()

    # STEP 6: Image Reconstruction
    # Combine preserved edges with denoised smooth regions and convert back to BGR.
    reconstructed_l = np.where(edge_mask, edge_preserved, smooth_filtered).astype(np.uint8)

    reconstructed_lab = cv2.merge((reconstructed_l, a_channel, b_channel))
    reconstructed_bgr = cv2.cvtColor(reconstructed_lab, cv2.COLOR_LAB2BGR)

    # The reconstructed_bgr is the final enhanced image, matching the report pipeline.
    return reconstructed_bgr


def main():
    """Process the input image and save the enhanced result in the adaptive output folder."""
    project_dir = Path(__file__).resolve().parent
    images_dir = project_dir / "images"
    output_dir = project_dir / "outputs" / "adaptive"
    output_dir.mkdir(parents=True, exist_ok=True)

    input_path = find_input_image(images_dir)
    input_image = load_image(input_path)
    enhanced_image = apply_adaptive_edge_aware(input_image)

    output_path = output_dir / "enhanced_input.jpg"
    cv2.imwrite(str(output_path), enhanced_image)

    print(f"Enhanced image saved to: {output_path}")


if __name__ == "__main__":
    main()

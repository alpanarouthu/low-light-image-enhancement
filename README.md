# Adaptive Edge-Aware Low-Light Image Enhancement

An explainable image-processing pipeline that improves visibility in low-light images while preserving important edges and details.

## Objective

Low-light enhancement can brighten images while also increasing noise or blurring edges. This project explores an adaptive pipeline that combines local contrast enhancement with edge-aware denoising.

## Pipeline

Input image → CLAHE contrast enhancement → Canny edge detection → region classification → adaptive denoising → image reconstruction

## Project files

- `main.py` — Enhances `images/input.png` and saves the result to `outputs/adaptive/enhanced_input.jpg`.
- `evaluate.py` — Evaluates the method on available LOL `eval15` image pairs and reports average PSNR and SSIM.
- `report_results.py` — Creates comparison figures for selected samples.
- `requirements.txt` — Lists the Python dependencies.
- `images/` — Holds the input image used by `main.py`.

## Setup

1. Clone this repository and open its folder in a terminal.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Place an image named `input.png` in the `images/` folder.
4. Run the enhancement:

   ```bash
   python main.py
   ```

The enhanced image is saved to `outputs/adaptive/enhanced_input.jpg`.

## Evaluation

`evaluate.py` expects the LOL `eval15` low-light and reference image pairs to be available locally. The dataset is not included in this repository. The script reports missing pairs and computes PSNR and SSIM for the pairs it can use.

Higher PSNR and SSIM values generally indicate better fidelity and structural similarity to the reference images.

## Notes

This repository contains the adaptive edge-aware enhancement method described above. It does not include the LOL dataset.

# SVT Face-Off: Facial Recognition with Singular Value Thresholding Inpainting

**Course:** Math 176 – Numerical Analysis I (Mini-Project)  
**Environment:** MATLAB

## Overview

This repository investigates the empirical performance of **Singular Value Thresholding (SVT)** for low-rank matrix completion (image inpainting) and its downstream impact on **QR-based least-squares facial recognition** ("Face-Off"). 

When facial images suffer from random missing-pixel corruption (at $10\%$, $30\%$, and $50\%$ loss), standard least-squares identification accuracy degrades. By reconstructing the missing pixels using SVT prior to classification, this project evaluates both image reconstruction fidelity (RMSE and PSNR) and recognition accuracy/confidence across the AT&T (ORL) Database of Faces.

---

## Requirements & Dataset Setup

- **Software:** MATLAB (no specialized toolboxes required beyond standard Image Processing functions like `imread` and `imshow`).
- **Dataset:** The AT&T/ORL Face Database (`s1/` through `s40/`, each containing grayscale images `1.pgm` through `10.pgm` of size $112 \times 92$).
  - Place the subject folders (`s1`, `s2`, ..., `s40`) in the root directory of this repository (or in a direct subfolder—`SVT_Faceoff.m` will automatically locate them).

---

## Reproducibility: How to Run

To reproduce the primary results, tables, and visual comparisons used in the report:

1. Open MATLAB and set your **Current Folder** to the root directory of this repository.
2. Run the main benchmark script:
   ```matlab
   SVT_Faceoff
   ```
   This script automatically:
   - Loads poses `1:9` of all available subjects to build the library matrix and computes its reduced QR factorization ($A = QR$).
   - Tests pose `10` across all subjects at missing pixel rates of $10\%$, $30\%$, and $50\%$ using a fixed random seed (`rng(42)`).
   - Outputs a summary table in the Command Window (`OrigAccPct`, `DamagedAccPct`, `SVTAccPct`, `MeanPSNR_dB`, `MeanSVTConf`).
   - Generates a visual comparison figure showing the original, damaged, and SVT-reconstructed images for the first subject.

### Additional Test Scripts
- **`test_orig_missing_inpaint.m`** — Single-image SVT inpainting test on Subject 4, Pose 3 using baseline threshold $\tau = 5\sqrt{mn}$ (`rng(1)`).
- **`test_MODIFIED_fromStudy.m`** — Single-image SVT inpainting test using a higher threshold $\tau = 100\sqrt{mn}$ (`rng(1)`) to study parameter sensitivity.
- **`test_missingpixels.m`** — Unit test verifying the random missing-pixel masking logic at $10\%$, $30\%$, and $50\%$.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `SVT_Faceoff.m` | **Main experiment script.** Runs the full QR face recognition benchmark on original, damaged, and SVT-reconstructed images. |
| `svt_inpaint.m` | Implements the iterative Singular Value Thresholding (SVT) algorithm for grayscale image inpainting. |
| `identiface.m` | Performs least-squares facial identification using precomputed reduced QR factors ($Q, R$), returning the predicted subject and a confidence score in $[0, 1]$. |
| `missingpixels.m` | Randomly removes a specified percentage of pixels from an image and returns the damaged image alongside a logical observation mask $\Omega$. |
| `loadface.m` | Loads a specified subject and pose `.pgm` file as a double-precision column vector. |
| `showfaces.m` | Utility function to display up to 16 face column vectors in a grid. |
| `test_orig_missing_inpaint.m` | Baseline single-image SVT inpainting test ($\tau = 5\sqrt{112 \times 92}$). |
| `test_MODIFIED_fromStudy.m` | Modified single-image SVT inpainting test ($\tau = 100\sqrt{112 \times 92}$). |
| `test_missingpixels.m` | Verification script for `missingpixels.m` assertions and visualization. |

---

## Experimental Parameters

The core parameters used in `SVT_Faceoff.m` are documented below for exact reproducibility:

- **Random Seed:** `rng(42)` (for `SVT_Faceoff.m`), `rng(1)` (for single-image test scripts).
- **Image Dimensions:** $m \times n = 112 \times 92$ ($10,304$ pixels).
- **Missing Rates:** $10\%$, $30\%$, $50\%$.
- **SVT Threshold ($\tau$):** Rate-adaptive formula $\tau = (12 + 0.45 \times \text{rate}) \cdot \sqrt{mn}$ in `SVT_Faceoff.m`.
- **SVT Step Size ($\delta$):** $\delta = \min\!\left(\frac{mn}{|\Omega|} \cdot 0.85,\, 1.95\right)$, satisfying $0 < \delta < 2$.
- **Stopping Criteria:** `maxIter = 1000`, relative Frobenius residual tolerance `tol = 1e-4` (`1e-5` in single-image tests).
- **Evaluation Metrics:**
  - **RMSE / PSNR (dB):** Computed strictly over the missing pixels ($\sim\Omega$).
  - **Recognition Accuracy (%):** Exact match rate of `identiface.m` against true subject labels.
  - **Confidence Score:** Defined as $\text{margin} \times (1 - \rho)$, combining the gap between the top two normalized subject scores and the relative residual $\rho = \frac{\|z - QQ^T z\|_2}{\|z\|_2}$.

---

## Notes & Troubleshooting

- If MATLAB throws an error stating it cannot find `s1/1.pgm`, ensure the AT&T/ORL dataset folders (`s1`–`s40`) are extracted inside the project folder.
- All scripts preserve original observed pixels exactly in the final output ($X(\Omega) = M(\Omega)$) and clamp reconstructed pixel values to $[0, 255]$ before evaluation in `SVT_Faceoff.m`.

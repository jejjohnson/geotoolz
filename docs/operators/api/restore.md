# Restore

Denoising, despeckling, destriping, gap-fill, and inpainting operators.

- **Denoising:** `BilateralDenoise`, `GaussianDenoise`, `MedianDenoise`, `NLMeans`, `DenoisePCA`,
  `MNF` (minimum noise fraction, Green et al. 1988; `fit` / `transform` / `inverse`)
- **Edge-preserving denoising:** `TVDenoise` (total variation, Rudin et al. 1992)
- **Picking the strength:** `CalibrateDenoiser` tries a grid of strengths for any denoiser and keeps
  the one that best predicts held-out pixels (Noise2Self, Batson & Royer 2019), so no clean
  reference is needed. It assumes noise that is independent between pixels: destripe first, and
  calibrate before reprojecting
- **SAR despeckle:** `DespeckleLee` (Lee 1980), `DespeckleRefinedLee`, `DespeckleFrost` (Frost 1982)
- **Destripe:** `DestripeColumn`, `MomentMatching` (per-column gain + offset, Gadallah et al. 2000)
- **Gap fill:** `GapFillNearest`, `GapFillIDW`, `GapFillInpaintBiharmonic`, `GapFillLaplacian`
- **Outlier handling:** `OutlierMask`, `ReplaceOutliers` (saturation flags: `geoops.qa.MaskSaturated`)
- **Tier-A primitives:** `bilateral_denoise`, `gaussian_denoise`, `median_denoise`, `nl_means`,
  `pca_denoise`, `tv_denoise`, `calibrate_denoiser`, `despeckle_lee`, `despeckle_refined_lee`, `despeckle_frost`, `destripe_column`,
  `gap_fill_nearest`, `gap_fill_idw`, `gap_fill_biharmonic`, `gap_fill_laplacian`, `outlier_mask`,
  `replace_outliers`

::: geoops.restore

# Image processing from scratch

[![tests](https://github.com/B-SHUBHAKER/image-processing-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/B-SHUBHAKER/image-processing-from-scratch/actions/workflows/tests.yml)

Classical image processing in plain NumPy: the operations every medical-imaging
pipeline starts with. Each function is checked against the OpenCV call it mirrors.

| Function | What it does | Checked against |
|---|---|---|
| `correlate2d` | sliding-window filtering, reflect-101 border | `cv2.filter2D` |
| `gaussian_kernel_1d`, `gaussian_blur` | sampled, normalised Gaussian | `cv2.getGaussianKernel` |
| `sobel` | 3x3 derivative = smoothing x difference | `cv2.Sobel` |
| `otsu_threshold` | threshold maximising between-class variance | `cv2.threshold(..., THRESH_OTSU)` |
| `equalize_hist` | grey levels mapped through the cumulative histogram | `cv2.equalizeHist` (within 1 level) |
| `erode`, `dilate`, `opening`, `closing` | min / max over a square | `cv2.erode`, `cv2.dilate` |
| `label` | two-pass connected components with union-find, 4 or 8 neighbours | `cv2.connectedComponents` (same partition) |
| `resize_bilinear` | bilinear resize, pixel-centre aligned | `cv2.resize(..., INTER_LINEAR)` |

## Key equations

- Correlation: `g(y,x) = sum_ij k(i,j) f(y+i-ry, x+j-rx)`
- Otsu: choose `t` maximising `w0(t) w1(t) (mu0(t) - mu1(t))^2`
- Equalisation: `s = round((cdf(r) - cdf_min) * 255 / (N - cdf_min))`

## Run

```bash
pip install -r requirements.txt
python -m pytest -q
```

Teaching code; for production use OpenCV or scikit-image. Study notes: [STUDY_REPORT.md](STUDY_REPORT.md).

## Licence

MIT.

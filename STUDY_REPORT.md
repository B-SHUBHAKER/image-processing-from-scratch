# Study report: image processing from scratch

## Why this repository
Every cytology or colposcopy pipeline begins with filtering, thresholding and
morphology. Writing them once by hand, and matching OpenCV exactly, shows what the
library calls actually compute.

## Topic by topic
**Correlation vs convolution.** OpenCV's `filter2D` correlates (no kernel flip).
For symmetric kernels the two agree. The border rule matters at the edges:
reflect-101 mirrors without repeating the edge pixel.

**Gaussian blur.** Separable: a 2-D Gaussian is the outer product of two 1-D ones,
so k x k work becomes 2k per pixel.

**Sobel.** Outer product of a smoothing vector [1 2 1] and a difference [-1 0 1].
The smoothing makes it less noise-sensitive than a plain difference.

**Otsu.** For every threshold, the two classes have weights w0, w1 and means
mu0, mu1. Maximising the between-class variance is the same as minimising the
within-class variance; it needs only the histogram, so it is O(256).

**Histogram equalisation.** Maps each level through the cumulative distribution
so output levels are spread evenly. Rounding causes at most one-level differences
from OpenCV.

**Morphology.** Erosion = local minimum (shrinks bright objects), dilation = local
maximum. Opening removes small bright specks; closing fills small dark holes.

**Connected components.** Pass 1 gives provisional labels and records which labels
touch (union-find); pass 2 replaces each label by its root. 4- vs 8-connectivity
changes whether diagonal pixels join.

**Bilinear resize.** Output pixel centres map back to input coordinates
`(i + 0.5) * scale - 0.5`; the value is a weighted mean of the four neighbours.

## Questions to be ready for
1. Why does Otsu fail on a histogram with very unequal class sizes?
2. What changes if the border is zero-padded instead of reflected?
3. Why is opening followed by closing a common clean-up for segmentation masks?
4. How would you make `label` fast enough for a whole-slide image?

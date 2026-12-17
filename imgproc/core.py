"""Filtering, thresholding, histogram, morphology, labelling and resizing in plain NumPy.

Every function mirrors one OpenCV call so the result can be checked against it
(see tests/). Images are 2-D arrays; uint8 unless stated.
"""
import numpy as np


def pad_reflect101(img, ry, rx):
    """OpenCV's default border (BORDER_REFLECT_101): gfedcb|abcdefgh|gfedcba."""
    return np.pad(img, ((ry, ry), (rx, rx)), mode="reflect")


def correlate2d(img, kernel):
    """Sliding-window correlation (what cv2.filter2D computes; no kernel flip)."""
    img = np.asarray(img, float)
    k = np.asarray(kernel, float)
    ry, rx = k.shape[0] // 2, k.shape[1] // 2
    p = pad_reflect101(img, ry, rx)
    out = np.zeros_like(img)
    for i in range(k.shape[0]):
        for j in range(k.shape[1]):
            out += k[i, j] * p[i:i + img.shape[0], j:j + img.shape[1]]
    return out


def gaussian_kernel_1d(ksize, sigma):
    """Sampled Gaussian, normalised to sum 1 (cv2.getGaussianKernel)."""
    x = np.arange(ksize) - (ksize - 1) / 2
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def gaussian_blur(img, ksize, sigma):
    g = gaussian_kernel_1d(ksize, sigma)
    return correlate2d(img, np.outer(g, g))


def sobel(img, dx, dy):
    """3x3 Sobel derivative: smoothing [1 2 1] across, difference [-1 0 1] along."""
    smooth, diff = np.array([1, 2, 1.0]), np.array([-1, 0, 1.0])
    ky = diff if dy else smooth
    kx = diff if dx else smooth
    return correlate2d(img, np.outer(ky, kx))


def otsu_threshold(img):
    """Threshold maximising the between-class variance w0 w1 (mu0 - mu1)^2."""
    hist = np.bincount(np.asarray(img, np.uint8).ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    w0 = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    w1 = 1 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_t * w0 - mu) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = 0
    return int(np.argmax(between))


def equalize_hist(img):
    """Map each grey level through the normalised cumulative histogram."""
    img = np.asarray(img, np.uint8)
    hist = np.bincount(img.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    cdf_min = cdf[np.nonzero(hist)[0][0]]
    n = img.size
    if n == cdf_min:
        return img.copy()
    lut = np.clip(np.round((cdf - cdf_min) * 255.0 / (n - cdf_min)), 0, 255).astype(np.uint8)
    return lut[img]


def _morph(img, size, op):
    r = size // 2
    fill = 255 if op is np.minimum else 0          # border never wins
    p = np.pad(np.asarray(img), r, mode="constant", constant_values=fill)
    out = p[r:r + img.shape[0], r:r + img.shape[1]].copy()
    for i in range(size):
        for j in range(size):
            out = op(out, p[i:i + img.shape[0], j:j + img.shape[1]])
    return out


def erode(img, size=3):
    """Minimum over a size x size square."""
    return _morph(img, size, np.minimum)


def dilate(img, size=3):
    """Maximum over a size x size square."""
    return _morph(img, size, np.maximum)


def opening(img, size=3):
    return dilate(erode(img, size), size)


def closing(img, size=3):
    return erode(dilate(img, size), size)


def label(binary, connectivity=8):
    """Two-pass connected-component labelling with union-find. 0 = background."""
    b = np.asarray(binary) > 0
    h, w = b.shape
    lab = np.zeros((h, w), int)
    parent = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    offs = [(-1, 0), (0, -1)] + ([(-1, -1), (-1, 1)] if connectivity == 8 else [])
    for y in range(h):
        for x in range(w):
            if not b[y, x]:
                continue
            ns = [lab[y + dy, x + dx] for dy, dx in offs
                  if 0 <= y + dy and 0 <= x + dx < w and lab[y + dy, x + dx]]
            if not ns:
                parent.append(len(parent))
                lab[y, x] = len(parent) - 1
            else:
                m = min(find(n) for n in ns)
                lab[y, x] = m
                for n in ns:
                    parent[find(n)] = m
    roots = {}
    for y, x in zip(*np.nonzero(lab)):
        r = find(lab[y, x])
        lab[y, x] = roots.setdefault(r, len(roots) + 1)
    return len(roots), lab


def resize_bilinear(img, out_h, out_w):
    """Bilinear resize with pixel-centre alignment (cv2.INTER_LINEAR geometry)."""
    img = np.asarray(img, float)
    h, w = img.shape
    ys = np.clip((np.arange(out_h) + 0.5) * h / out_h - 0.5, 0, h - 1)
    xs = np.clip((np.arange(out_w) + 0.5) * w / out_w - 0.5, 0, w - 1)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1); x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None]; wx = (xs - x0)[None, :]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy

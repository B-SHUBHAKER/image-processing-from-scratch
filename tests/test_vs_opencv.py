import cv2
import numpy as np
import pytest

from imgproc import core

rng = np.random.default_rng(0)
IMG = rng.integers(0, 256, (37, 53), dtype=np.uint8)


def test_correlation_matches_filter2d():
    k = rng.normal(size=(5, 3))
    ref = cv2.filter2D(IMG.astype(float), -1, k)
    assert np.allclose(core.correlate2d(IMG, k), ref, atol=1e-9)


@pytest.mark.parametrize("ksize,sigma", [(3, 0.8), (5, 1.1), (7, 2.0)])
def test_gaussian_kernel(ksize, sigma):
    ref = cv2.getGaussianKernel(ksize, sigma).ravel()
    assert np.allclose(core.gaussian_kernel_1d(ksize, sigma), ref, atol=1e-12)


@pytest.mark.parametrize("dx,dy", [(1, 0), (0, 1)])
def test_sobel(dx, dy):
    ref = cv2.Sobel(IMG.astype(float), cv2.CV_64F, dx, dy, ksize=3)
    assert np.allclose(core.sobel(IMG, dx, dy), ref, atol=1e-9)


def test_otsu_on_two_level_image():
    img = np.r_[rng.normal(60, 10, 3000), rng.normal(170, 15, 2000)].clip(0, 255).astype(np.uint8).reshape(50, 100)
    t, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert core.otsu_threshold(img) == int(t)


def test_equalize_hist():
    img = (rng.beta(2, 5, (40, 40)) * 255).astype(np.uint8)
    assert np.abs(core.equalize_hist(img).astype(int) - cv2.equalizeHist(img).astype(int)).max() <= 1


@pytest.mark.parametrize("size", [3, 5])
def test_erode_dilate(size):
    k = np.ones((size, size), np.uint8)
    assert np.array_equal(core.erode(IMG, size), cv2.erode(IMG, k))
    assert np.array_equal(core.dilate(IMG, size), cv2.dilate(IMG, k))


@pytest.mark.parametrize("conn", [4, 8])
def test_labelling_partitions_match(conn):
    b = (rng.random((40, 40)) > 0.6).astype(np.uint8)
    n_ref, ref = cv2.connectedComponents(b, connectivity=conn)
    n, lab = core.label(b, conn)
    assert n == n_ref - 1                                        # OpenCV counts the background
    pairs = set(zip(lab[b > 0].tolist(), ref[b > 0].tolist()))   # same partition, any numbering
    assert len(pairs) == n


def test_resize_bilinear_upscale():
    small = IMG[:10, :12]
    ref = cv2.resize(small.astype(np.float32), (31, 23), interpolation=cv2.INTER_LINEAR)
    assert np.abs(core.resize_bilinear(small, 23, 31) - ref).max() < 1e-3

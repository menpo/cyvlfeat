import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.datasets import face
import cyvlfeat
from cyvlfeat.sift.phow import phow
import pytest


# only the descriptor size is checked and phow is slow on the full image, so use a crop
img_rgb = np.ascontiguousarray(face(gray=False)[:192, :256]).astype(np.float32)
img_gray = np.ascontiguousarray(face(gray=True)[:192, :256]).astype(np.float32)


@pytest.mark.parametrize('color', ['gray', 'rgb', 'hsv', 'opponent'])
def test_phow(color):
    if color == 'gray':
        frames, descriptors = phow(img_gray, color=color)
        assert descriptors.shape[1] == 128
    else:
        frames, descriptors = phow(img_rgb, color=color)
        assert descriptors.shape[1] == 128*3


@pytest.mark.parametrize('color', ['rgb', 'hsv', 'opponent'])
def test_phow_accepts_plain_2d_grey_image(color):
    # #80: a plain 2-D greyscale array (as sift/dsift accept) crashed the
    # non-gray branch with IndexError on I.shape[2] before the intended
    # grey-stacking branch could run. It must stack like [H, W, 1] does.
    frames, descriptors = phow(img_gray.copy(), color=color)
    assert descriptors.shape[1] == 128*3
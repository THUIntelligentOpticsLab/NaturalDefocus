from typing import Union, Sequence, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import cv2
from PIL import Image
from torchmetrics.functional.image import structural_similarity_index_measure as ssim

def space_to_depth(x, block_size):
    """
    Equivalent of tf.space_to_depth.
    """
    return F.pixel_unshuffle(x, block_size)

def depth_to_space(x, block_size):
    """
    Equivalent of tf.depth_to_space.
    """
    return F.pixel_shuffle(x, block_size)

def init_weights(shape, init_method='xavier', xavier_params=(None, None), r=0.5):
    """
    Initialize weights for a Conv2d layer.
    """
    if init_method == 'xavier':
        (fan_in, fan_out) = xavier_params
        if fan_in is None or fan_out is None:
            # Fallback for shape if fan_in, fan_out not provided
            num_input_fmaps = shape[1]
            num_output_fmaps = shape[0]
            receptive_field_size = 1
            if len(shape) > 2:
                receptive_field_size = shape[2] * shape[3]
            fan_in = num_input_fmaps * receptive_field_size
            fan_out = num_output_fmaps * receptive_field_size

        high = np.sqrt(r * 2.0 / (fan_in + fan_out))
        low = -high
        return nn.Parameter(torch.FloatTensor(shape).uniform_(low, high))
    else:
        return nn.Parameter(torch.randn(shape))

def arcsin_hack(x):
    x = torch.clamp(x, -1.0, 1.0)
    return torch.asin(x)

def circ_filter(w):
    """
    Reimplement matlab function fspecial('disk', rad) in PyTorch.
    """
    rad = w / 2.0
    rad = max(rad, 1e-6)
    rad2 = rad**2
    crad = np.ceil(rad - 0.5)
    l = torch.linspace(-crad, crad, int(2 * crad + 1))
    x, y = torch.meshgrid(l, l, indexing='xy')
    maxxy = torch.maximum(torch.abs(x), torch.abs(y))
    minxy = torch.minimum(torch.abs(x), torch.abs(y))

    m1_cond = (rad2 < (maxxy + 0.5)**2 + (minxy - 0.5)**2)
    m1 = torch.where(m1_cond, (minxy - 0.5), torch.sqrt(torch.abs(rad2 - (maxxy + 0.5)**2)))

    m2_cond = (rad2 > (maxxy - 0.5)**2 + (minxy + 0.5)**2)
    m2 = torch.where(m2_cond, (minxy + 0.5), torch.sqrt(torch.abs(rad2 - (maxxy - 0.5)**2)))

    sgrid = (rad2 * (0.5 * (arcsin_hack(m2 / rad) - arcsin_hack(m1 / rad)) + 0.25 * (torch.sin(2 * arcsin_hack(m2 / rad)) - torch.sin(2 * arcsin_hack(m1 / rad)))) -
             (maxxy - 0.5) * (m2 - m1) + (m1 - minxy + 0.5)) * \
            (((rad2 < (maxxy + 0.5)**2 + (minxy + 0.5)**2) & (rad2 > (maxxy - 0.5)**2 + (minxy - 0.5)**2)) |
             ((minxy == 0) & (maxxy - 0.5 < rad) & (maxxy + 0.5 >= rad))).float()

    sgrid = sgrid + ((maxxy + 0.5)**2 + (minxy + 0.5)**2 < rad2).float()

    cradint = int(crad)
    if 0 <= cradint < sgrid.shape[0] and 0 <= cradint < sgrid.shape[1]:
        sgrid[cradint, cradint] = min(np.pi * rad2, np.pi / 2)

    if (crad > 0) and (rad > crad - 0.5) and (rad2 < (crad - 0.5)**2 + 0.25):
        m1_val = torch.sqrt(rad2 - (crad - 0.5)**2)
        m1n = m1_val / rad
        sg0 = 2 * (rad2 * (0.5 * arcsin_hack(m1n) + 0.25 * torch.sin(2 * arcsin_hack(m1n))) - m1_val * (crad - 0.5))
        if 2 * cradint < sgrid.shape[0]:
            sgrid[2 * cradint, cradint] = sg0
        if 2 * cradint < sgrid.shape[1]:
            sgrid[cradint, 2 * cradint] = sg0
        sgrid[cradint, 0] = sg0
        sgrid[0, cradint] = sg0
        if 2 * cradint - 1 < sgrid.shape[0]:
            sgrid[2 * cradint - 1, cradint] -= sg0
        if 2 * cradint - 1 < sgrid.shape[1]:
            sgrid[cradint, 2 * cradint - 1] -= sg0
        if 1 < sgrid.shape[1]:
            sgrid[cradint, 1] -= sg0
        if 1 < sgrid.shape[0]:
            sgrid[1, cradint] -= sg0

    if 0 <= cradint < sgrid.shape[0] and 0 <= cradint < sgrid.shape[1]:
        sgrid[cradint, cradint] = min(sgrid[cradint, cradint].item(), 1.0)
    kernel = sgrid / torch.sum(sgrid)

    return kernel.shape[0], kernel.float()


def cal_psnr_focalstack(recon_fs, true_fs):
    """
    Calculate PSNR for a focal stack.
    recon_fs, true_fs: (N, 1, H, W)
    """
    # N, _, H, W = recon_fs.shape
    # PSNRs = np.zeros((N))
    # for n in range(N):
    #     recon = recon_fs[n, :, H-crop_width:crop_width, W-crop_width:crop_width]
    #     true = true_fs[n, :, H-crop_width:crop_width, W-crop_width:crop_width]
    #     mse = torch.mean((recon - true) ** 2)
    #     if mse == 0:
    #         PSNRs[n] = 100
    #     else:
    #         PSNRs[n] = 20 * torch.log10(1.0 / torch.sqrt(mse))
    # return PSNRs

    N, numViews, H, W = recon_fs.shape
    recon_fs = torch.reshape(recon_fs, (-1, 1, H, W))
    true_fs = torch.reshape(true_fs, (-1, 1, H, W))
    psnr_average = psnr_tensor(true_fs, recon_fs, data_range=1., dims=(1, 2, 3))

    return psnr_average

def cal_ssim_focalstack(recon_fs, true_fs):
    """
    Calculate SSIM for a focal stack.
    recon_fs, true_fs: (N, 1, H, W)
    """
    # N, _, H, W = recon_fs.shape
    # SSIMs = np.zeros((N))
    # for n in range(N):
    #     recon = recon_fs[n, ].cpu().numpy()
    #     true = true_fs[n, ].cpu().numpy()
    #     # squeeze channel dimension for scikit-image
    #     # recon = np.squeeze(recon, axis=0)
    #     # true = np.squeeze(true, axis=0)
    #     SSIMs[n] = ssim(true, recon, data_range=1.0)
    # return SSIMs

    N, numViews, H, W = recon_fs.shape
    recon_fs = torch.reshape(recon_fs, (-1, 1, H, W))
    true_fs = torch.reshape(true_fs, (-1, 1, H, W))
    psnr_average = ssim_tensor(true_fs, recon_fs, data_range=1.)

    return psnr_average

def psnr_tensor(image_true: torch.Tensor, image_test: torch.Tensor, data_range=1, dims: tuple=(1, 2, 3)):
    """
    Compute the peak signal-to-noise ratio (PSNR) for an image.

    Parameters
    ----------
    image_true : torch.Tensor
        Ground-truth image, same shape as im_test.
    image_test : torch.Tensor
        Test image.
    data_range : int, optional
        The data range of the input image (distance between minimum and
        maximum possible values).  By default, this is estimated from the image
        data-type.

    Returns
    -------
    psnr : float
        The PSNR metric.
    """

    def mean_squared_error(image0: torch.Tensor, image1: torch.Tensor, dims: tuple = (1, 2, 3)):
        """
        Compute the mean-squared error between two images.

        Parameters
        ----------
        image0, image1 : torch.Tensor
            Images.  Any dimensionality, must have same shape.

        Returns
        -------
        mse : float
            The mean-squared error (MSE) metric.
        """
        check_shape_equality(image0, image1)
        return torch.mean((image0 - image1) ** 2, dims)

    check_shape_equality(image_true, image_test)

    if image_true.dtype != image_test.dtype:
        raise ValueError("Inputs have mismatched dtype.  Setting data_range based on "
                         "image_true.")

    err = mean_squared_error(image_true, image_test, dims)
    return torch.mean(torch.as_tensor(10 * torch.log10((data_range ** 2) / err)))
def check_shape_equality(im1: torch.Tensor, im2: torch.Tensor):
    """Raise an error if the shape do not match."""
    if not im1.shape == im2.shape:
        raise ValueError('Input images must have the same dimensions.')
    return
def ssim_tensor(image_test: torch.Tensor, image_true: torch.Tensor,
                gaussian_kernel: bool = True,
                sigma: Union[float, Sequence[float]] = 1.5,
                kernel_size: Union[int, Sequence[int]] = 11,
                data_range: Optional[Union[float, Tuple[float, float]]] = None,
                return_full_image: bool = False,):
    """
    https://stackoverflow.com/questions/73828843/python-torchmetric-ssim-depends-on-batch-size
    """
    check_shape_equality(image_test, image_true)
    return ssim(image_test, image_true, gaussian_kernel=gaussian_kernel, sigma=sigma, kernel_size=kernel_size, data_range=data_range, return_full_image=return_full_image)

def calImageGradients(images):
    """
    Calculate image gradients.
    images: (N, C, H, W)
    """
    dx = images[:, :, :, 1:] - images[:, :, :, :-1]
    dy = images[:, :, 1:, :] - images[:, :, :-1, :]
    return dx, dy

def save_png(x, fn):
    """
    Save tensor as PNG.
    x: (H, W, C)
    """
    im = Image.fromarray((255 * np.clip(x.cpu().numpy(), 0, 1)).astype('uint8'))
    im.convert('RGB').save(fn)

def save_tiff(x, fn):
    """
    Save tensor as TIFF.
    x: (H, W, C)
    """
    im = (65535 * np.clip(x.cpu().numpy(), 0, 1)).astype('uint16')
    im = np.flip(im, axis=2)
    cv2.imwrite(fn, im)
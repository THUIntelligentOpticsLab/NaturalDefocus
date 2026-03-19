# util.py
import os
import random
from typing import Union, Sequence, Optional, Tuple

import imageio
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
import torchvision.transforms.v2.functional as visionF

import numpy as np
import torch
import torch.nn.functional as F
import math
import cv2
from PIL import Image
import matplotlib.pyplot as plt

RENORM_SCALE = 1.0

def np_space_to_depth(x, block_size):
    x = np.asarray(x)
    batch, height, width, depth = x.shape # NHWC
    reduced_height = height // block_size
    reduced_width = width // block_size
    y = x.reshape(batch, reduced_height, block_size,
                         reduced_width, block_size, depth)
    z = np.swapaxes(y, 2, 3).reshape(batch, reduced_height, reduced_width, -1)
    return z

def interleave_np(r, x):
    # NCHW
    if r == 1:
        return x
    else:
        return np.transpose(np_space_to_depth(np.transpose(x, (0, 2, 3, 1)), r), (0, 3, 1, 2))

def interleave(r, x):
    # NCHW
    if r == 1:
        return x
    else:
        return F.pixel_unshuffle(x, r)

def deinterleave(r, x):
    if r == 1:
        return x
    else:
        return F.pixel_shuffle(x, r)

def init_weights(shape, init_method='xavier', xavier_params=(None, None), r=0.5):
    (fan_in, fan_out) = xavier_params
    filtersize = shape[1] * shape[2]
    high = np.sqrt(r * 2.0 / (fan_in + fan_out))
    low = -high
    return torch.nn.Parameter(torch.empty(*shape).uniform_(low, high))

def arcsin_hack(x):
    x = np.minimum(x, 1)
    x = np.maximum(x, -1)
    return np.arcsin(x)

def circ_filter(w):
    rad = w / 2
    rad = np.maximum(rad, 1e-6)  # prevent zero-divide
    rad2 = rad ** 2
    crad = np.ceil(rad - 0.5)
    l = np.linspace(-crad, crad, 2 * crad + 1)
    [x, y] = np.meshgrid(l, l)
    maxxy = np.maximum(np.abs(x), np.abs(y))
    kernel = (maxxy < rad).astype(np.float32)
    return kernel.shape[0], kernel

def calCoC(D, film_len_dist, dp_focal, fov, H, W, imW, dm, cocScale):
    dp_dm = 1. / dm.reshape((H, W))  # diopter
    dp_focal_length = 1. / film_len_dist + dp_focal
    coc_physical = D * abs((dp_focal_length - dp_dm) / (dp_focal_length - dp_focal) - 1)
    film_width = 2 * film_len_dist * np.tan(fov / 2.)
    coc_pixels = coc_physical / film_width * imW
    coc_pixels = coc_pixels / cocScale
    return coc_pixels

def calImageGradients(images):
    # x is a 4-D tensor NCHW
    dx = images[..., :, 1:] - images[..., :, :-1]
    dy = images[..., 1:, :] - images[..., :-1, :]
    return dx, dy

def calSecondOrderGradients(images):
    # x is a 4-D tensor NCHW
    dxx = images[..., :, 2:] - 2 * images[..., :, 1:-1] + images[..., :, :-2]
    dyy = images[..., 2:, :] - 2 * images[..., 1:-1, :] + images[..., :-2, :]
    return dxx, dyy

def sobel_operator(images):
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=images.device).reshape(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=images.device).reshape(1, 1, 3, 3)

    if images.dim() == 4:
        C = images.shape[1]
        sobel_x = sobel_x.repeat(C, 1, 1, 1)
        sobel_y = sobel_y.repeat(C, 1, 1, 1)
        grad_x = F.conv2d(images, sobel_x, padding='same', groups=C)
        grad_y = F.conv2d(images, sobel_y, padding='same', groups=C)
    elif images.dim() == 3:
        grad_x = F.conv2d(images.unsqueeze(1), sobel_x, padding='same').squeeze(1)
        grad_y = F.conv2d(images.unsqueeze(1), sobel_y, padding='same').squeeze(1)
    else: # Assumes 2D
        grad_x = F.conv2d(images.unsqueeze(0).unsqueeze(0), sobel_x, padding='same').squeeze()
        grad_y = F.conv2d(images.unsqueeze(0).unsqueeze(0), sobel_y, padding='same').squeeze()

    return grad_x, grad_y


def roberts_operator(images):
    # NDCHW format expected
    roberts_gx = images[..., :-1, :-1] - images[..., 1:, 1:]
    roberts_gy = images[..., :-1, 1:] - images[..., 1:, :-1]

    return roberts_gx, roberts_gy

def cal_ssim_focalstack(recon_fs, true_fs, crop_width):
    # C-H-W-N
    C = recon_fs.shape[0]
    H = recon_fs.shape[1]
    W = recon_fs.shape[2]
    N = recon_fs.shape[3]
    SSIMs = np.zeros((N))
    y_pred = np.transpose(recon_fs[:, crop_width:H-crop_width, crop_width:W-crop_width, :], [3, 1, 2, 0])  # NHWC
    y_true = np.transpose(true_fs[:, crop_width:H-crop_width, crop_width:W-crop_width, :], [3, 1, 2, 0])  # NHWC
    SSIMs = [torch_ssim(torch.tensor(y_pred[i]), torch.tensor(y_true[i])).item() for i in range(N)]
    return np.array(SSIMs)

def torch_ssim(img1, img2):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    mu1 = img1.mean()
    mu2 = img2.mean()
    sigma1 = img1.var()
    sigma2 = img2.var()
    covariance = ((img1 - mu1) * (img2 - mu2)).mean()
    ssim = ((2 * mu1 * mu2 + C1) * (2 * covariance + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1 + sigma2 + C2))
    return ssim

def log10(x):
    x = torch.as_tensor(x)
    numerator = torch.log(x)
    denominator = torch.log(torch.tensor(10.0, dtype=numerator.dtype))
    return numerator / denominator

def cal_psnr_focalstack(recon_fs, true_fs, crop_width):
    C = recon_fs.shape[0]
    H = recon_fs.shape[1]
    W = recon_fs.shape[2]
    N = recon_fs.shape[3]
    PSNRs = np.zeros((N))
    for n in range(N):
        diff = recon_fs[:, crop_width:H-crop_width, crop_width:W-crop_width, n] - true_fs[:, crop_width:H-crop_width, crop_width:W-crop_width, n]
        rmse = math.sqrt(np.mean(diff**2.))
        PSNRs[n] = 20 * math.log10(1.0 / rmse)
    return PSNRs

def save_png(x, fn):
    im = Image.fromarray((255 * x).astype('uint8'))
    im.convert('RGB').save(fn)

def save_tiff(x, fn):
    im = (65535 * x).astype('uint16')
    im = np.flip(im, axis=2)
    cv2.imwrite(fn, im)

def image_tensor_padding(image, data_format="nchw", pad_factor=2, pad_var=0):
    """
    Pads the image by a factor of `pad_factor` with constant value `pad_var`.
    :param image: Tensor image
    :param data_format: HWC or NCHW
    :param pad_factor: Factor by which to pad the image
    :param pad_var: Padding value
    :return: Padded tensor
    """
    if not torch.is_tensor(image):
        raise Exception("Padding only supported for tensors")

    img_resolution = image.shape

    if data_format.upper() == "HWC":
        M = img_resolution[0]
        N = img_resolution[1]
    elif data_format.upper() == "NCHW":
        M = img_resolution[-2]
        N = img_resolution[-1]
    else:
        raise ValueError(f"Unsupported data format: {data_format}")

    # Compute padding, handling even and odd sizes properly
    pad_M_total = (pad_factor - 1) * M
    pad_N_total = (pad_factor - 1) * N

    pad_M1 = pad_M_total // 2
    pad_M2 = pad_M_total - pad_M1
    pad_N1 = pad_N_total // 2
    pad_N2 = pad_N_total - pad_N1

    if data_format.upper() == "HWC":
        image = torch.nn.functional.pad(image, (0, 0, pad_N1, pad_N2, pad_M1, pad_M2), mode="constant", value=pad_var)
    elif data_format.upper() == "NCHW":
        image = torch.nn.functional.pad(image, (pad_N1, pad_N2, pad_M1, pad_M2), mode="constant", value=pad_var)

    return image  # Returns the padded tensor

def image_tensor_padding_deploy(image, data_format="nchw", pad_factor=2, pad_var=0):
    """
    Pads the image by a factor of `pad_factor` with constant value `pad_var`.
    :param image: Tensor image
    :param data_format: HWC or NCHW
    :param pad_factor: Factor by which to pad the image
    :param pad_var: Padding value
    :return: Padded tensor
    """
    img_resolution = image.shape

    M = img_resolution[-2]
    N = img_resolution[-1]

    # Compute padding, handling even and odd sizes properly
    pad_M_total = (pad_factor - 1) * M
    pad_N_total = (pad_factor - 1) * N

    pad_M1 = pad_M_total // 2
    pad_M2 = pad_M_total - pad_M1
    pad_N1 = pad_N_total // 2
    pad_N2 = pad_N_total - pad_N1

    image_real = torch.real(image)
    image_imag = torch.imag(image)
    pad = (pad_N1, pad_N2, pad_M1, pad_M2)
    image_real_pad = torch.nn.functional.pad(image_real, pad, mode="constant", value=pad_var)
    image_imag_pad = torch.nn.functional.pad(image_imag, pad, mode="constant", value=pad_var)
    image_pad = torch.complex(image_real_pad, image_imag_pad)
    # image = torch.constant_pad_nd(image, (pad_N1, pad_N2, pad_M1, pad_M2), pad_var)

    return image_pad  # Returns the padded tensor



def impad(target_hw, image, image_format="NCHW", pad_val=0):
    """
    Pads an image to the target height and width (target_hw).
    :param target_hw: Target height and width as a tuple
    :param image: Image to be padded
    :param image_format: Image format (HWC, HW, NCHW, NCDHW)
    :param pad_val: Padding value
    :return: Padded image
    """

    def _pad(_image, pad_width, value):
        if torch.is_tensor(_image):
            _pad_width = tuple(reversed(pad_width))  # Reverse to match torch padding order
            __pad_width = tuple((j for i in range(len(_pad_width)) for j in _pad_width[i]))
            output = torch.nn.functional.pad(_image, pad=__pad_width, mode="constant", value=value)
        else:
            output = np.pad(_image, pad_width=pad_width, mode="constant", constant_values=value)
        return output

    h_target, w_target = target_hw[0], target_hw[1]

    if image_format == "HWC":
        h, w = image.shape[0], image.shape[1]
    elif image_format == "HW":
        h, w = image.shape[0], image.shape[1]
    elif image_format == "NCHW":
        h, w = image.shape[2], image.shape[3]
    elif image_format == "NCDHW":
        h, w = image.shape[3], image.shape[4]
    else:
        raise ValueError(f"Unsupported image format: {image_format}")

    h_pad_total = h_target - h
    w_pad_total = w_target - w

    h_pad1 = h_pad_total // 2
    h_pad2 = h_pad_total - h_pad1
    w_pad1 = w_pad_total // 2
    w_pad2 = w_pad_total - w_pad1

    if image_format == "HWC":
        image_padded = _pad(image, pad_width=((h_pad1, h_pad2), (w_pad1, w_pad2), (0, 0)), value=pad_val)
    elif image_format == "HW":
        image_padded = _pad(image, pad_width=((h_pad1, h_pad2), (w_pad1, w_pad2)), value=pad_val)
    elif image_format == "NCHW":
        image_padded = _pad(image, pad_width=((0, 0), (0, 0), (h_pad1, h_pad2), (w_pad1, w_pad2)), value=pad_val)
    elif image_format == "NCDHW":
        image_padded = _pad(image, pad_width=((0, 0), (0, 0), (0, 0), (h_pad1, h_pad2), (w_pad1, w_pad2)), value=pad_val)

    return image_padded


def crop(image,
         data_format="hwc",
         roi_shape=(1080, 1920),
         position="C",
         pad_val=None):
    """
    将图像裁剪成ROI_Resolution大小，被裁减掉的部分填充pad_val值
    :param image:           should be HWC, ndarray
    :param data_format:     HWC or NCHW or NDCHW
    :param roi_shape:       default is (1080, 1920)
    :param pad_val:         if pad_val==None, then no padding;
                            else padding the cropping the image to the original shape with value pad_val.
    :return:                return the padded image with shape: original(pad_val != None) or roi_resolution
    """
    position = position.upper()
    assert position in ["L", "R", "T", "B", "LT", "LB", "RT", "RB", "C"], "Invalid cropping position!"
    data_format = data_format.upper()
    img_resolution = image.shape

    # Ensure roi_shape doesn't exceed original image dimensions
    H_target = roi_shape[0]  # Clamp to image height
    W_target = roi_shape[1]  # Clamp to image width

    # Get the image's height and width based on format
    if data_format == "HWC":
        H = img_resolution[0]
        W = img_resolution[1]
    elif "CHW" in data_format:
        H = img_resolution[-2]
        W = img_resolution[-1]
    else:
        raise Exception("No suitable data format!")

    # assert H >= H_target and W >= W_target, "Target ROI exceeds image dimensions!"

    # Initialize cropping start and end based on position
    if position == "C":
        cropping_H_start = int((H - H_target) / 2)
        cropping_H_end = cropping_H_start + H_target  # Removed -1 for accurate slice
        cropping_W_start = int((W - W_target) / 2)
        cropping_W_end = cropping_W_start + W_target
    elif position == "L":
        cropping_H_start = int((H - H_target) / 2)
        cropping_H_end = cropping_H_start + H_target
        cropping_W_start = 0
        cropping_W_end = W_target
    elif position == "R":
        cropping_H_start = int((H - H_target) / 2)
        cropping_H_end = cropping_H_start + H_target
        cropping_W_start = W - W_target
        cropping_W_end = W
    elif position == "T":
        cropping_H_start = 0
        cropping_H_end = H_target
        cropping_W_start = int((W - W_target) / 2)
        cropping_W_end = cropping_W_start + W_target
    elif position == "B":
        cropping_H_start = H - H_target
        cropping_H_end = H
        cropping_W_start = int((W - W_target) / 2)
        cropping_W_end = cropping_W_start + W_target
    elif position == "LT":
        cropping_H_start = 0
        cropping_H_end = H_target
        cropping_W_start = 0
        cropping_W_end = W_target
    elif position == "LB":
        cropping_H_start = H - H_target
        cropping_H_end = H
        cropping_W_start = 0
        cropping_W_end = W_target
    elif position == "RT":
        cropping_H_start = 0
        cropping_H_end = H_target
        cropping_W_start = W - W_target
        cropping_W_end = W
    elif position == "RB":
        cropping_H_start = H - H_target
        cropping_H_end = H
        cropping_W_start = W - W_target
        cropping_W_end = W

    # Output image initialization with padding if needed
    output_image = None
    if pad_val is not None:
        # Create a padded image of the original size with pad_val
        output_image = np.ones_like(image) * pad_val if isinstance(image, np.ndarray) else torch.ones_like(image) * pad_val
        if data_format == "HWC":
            output_image[cropping_H_start:cropping_H_end, cropping_W_start:cropping_W_end, :] = \
                image[cropping_H_start:cropping_H_end, cropping_W_start:cropping_W_end, :]
        elif "CHW" in data_format:
            output_image[..., cropping_H_start:cropping_H_end, cropping_W_start:cropping_W_end] = \
                image[..., cropping_H_start:cropping_H_end, cropping_W_start:cropping_W_end]
    else:
        # Just crop the image without padding
        if data_format == "HWC":
            output_image = image[cropping_H_start:cropping_H_end, cropping_W_start:cropping_W_end, ...]
        elif "CHW" in data_format:
            output_image = image[..., cropping_H_start:cropping_H_end, cropping_W_start:cropping_W_end]

    return output_image

def crop_deploy(image,
         roi_shape=(1080, 1920)):
    """
    将图像裁剪成ROI_Resolution大小，被裁减掉的部分填充pad_val值
    :param image:           should be HWC, ndarray
    :param data_format:     HWC or NCHW or NDCHW
    :param roi_shape:       default is (1080, 1920)
    :param pad_val:         if pad_val==None, then no padding;
                            else padding the cropping the image to the original shape with value pad_val.
    :return:                return the padded image with shape: original(pad_val != None) or roi_resolution
    """
    img_resolution = image.shape

    # Ensure roi_shape doesn't exceed original image dimensions
    H_target = roi_shape[0]  # Clamp to image height
    W_target = roi_shape[1]  # Clamp to image width

    # Get the image's height and width based on format
    H = img_resolution[-2]
    W = img_resolution[-1]

    # Initialize cropping start and end based on position
    cropping_H_start = (H - H_target) // 2
    cropping_H_end = cropping_H_start + H_target  # Removed -1 for accurate slice
    cropping_W_start = (W - W_target) // 2
    cropping_W_end = cropping_W_start + W_target

    # Just crop the image without padding
    image_real = torch.real(image)
    image_imag = torch.imag(image)
    output_image_real = image_real[..., cropping_H_start:cropping_H_end, cropping_W_start:cropping_W_end]
    output_image_imag = image_imag[..., cropping_H_start:cropping_H_end, cropping_W_start:cropping_W_end]
    output_image = torch.complex(output_image_real, output_image_imag)

    return output_image


def psnr_tensor(image_true: torch.Tensor, image_test: torch.Tensor, data_range=1, dims: tuple=(-1, -2, -3), reduction: str="mean"):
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
    if reduction == "mean":
        return torch.mean(torch.as_tensor(10 * torch.log10((data_range ** 2) / err)))
    else:
        return torch.as_tensor(10 * torch.log10((data_range ** 2) / err))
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
                reduction: str = "elementwise_mean",
                return_full_image: bool = False,):
    """
    https://stackoverflow.com/questions/73828843/python-torchmetric-ssim-depends-on-batch-size
    """
    check_shape_equality(image_test, image_true)
    return ssim(image_test, image_true, gaussian_kernel=gaussian_kernel, sigma=sigma, kernel_size=kernel_size, data_range=data_range, reduction=reduction, return_full_image=return_full_image)



class Angular_Spectrum_Method:
    """
    角谱法算子实现：从纯相位SLM传播到z距离的像平面
    """

    def __init__(self,
                 wave_length,  # 波长
                 slm_resolution,  # slm分辨率
                 pixel_pitch,  # slm像素间距
                 gpu_id,
                 linear_convolution=True,
                 back_and_forth=False,):
        """
        角谱法初始化工作
        当使用NCHW是，默认输出为GPU上，使用HWC时，输出在CPU上

        注意1：线性卷积我们实现卷积的方式，其中的padding zeros和cropping都是计算操作，没有实际物理意义。所以image_resolution还是最终的图像大小，
        也是空间光调制器的大小。

        :param wave_length: 1*1*C
        :param slm_resolution: (row, column)
        :param pixel_pitch: scalar
        :param device: torch.device("cuda") or torch.device("cpu")
        :param linear_convolution: 实现线性卷积而非循环卷积，即使用线性卷积需要padding zeros，最后需要cropping
        """
        # 设置参数
        self.gpu_id = gpu_id
        self.linear_convolution = linear_convolution
        self.pixel_pitch = torch.as_tensor(pixel_pitch, device=self.gpu_id, dtype=torch.float32)
        self.num_color_num = wave_length.shape[2]
        self.slm_resolution = slm_resolution
        self.back_and_forth = back_and_forth
        self.H_exp = None
        self.mask = None

        # 线性卷积需要填充0
        if linear_convolution:
            self.image_resolution = (slm_resolution[0] * 2, slm_resolution[1] * 2, self.num_color_num)
        else:
            self.image_resolution = (slm_resolution[0], slm_resolution[1], self.num_color_num)
        # 填充0之后设置图像的行数目和列数目
        self.num_rows = torch.as_tensor(self.image_resolution[0], device=self.gpu_id)
        self.num_columns = torch.as_tensor(self.image_resolution[1], device=self.gpu_id)

        # 波长
        self.wave_length = torch.as_tensor(wave_length, device=self.gpu_id, dtype=torch.float32).permute(2, 0, 1)  # C*1*1
        self.wave_length = self.wave_length[None, None, ...]  # 1*1*C*1*1

        # 计算fx，fy，并变成坐标点坐标, 111HW(NDCHW)
        # f = [0, 1, ..., (n - 1) // 2, -(n // 2), ..., -1] / (d * n)
        self.fx = torch.fft.fftfreq(self.num_rows, self.pixel_pitch, device=self.gpu_id)  # 高频在中间
        self.fy = torch.fft.fftfreq(self.num_columns, self.pixel_pitch, device=self.gpu_id)
        self.fx, self.fy = torch.meshgrid(self.fx, self.fy, indexing='ij')
        self.fx = self.fx[None, None, None, ...]  # 1*1*1*H*W
        self.fy = self.fy[None, None, None, ...]  # 1*1*1*H*W

    def compute_H_filter(self, z):
        # no-shifted H filter.
        height = self.pixel_pitch * self.num_rows
        width = self.pixel_pitch * self.num_columns
        fy_max = 1 / torch.sqrt(torch.square(2 * z / width) + 1) / self.wave_length  # 1*1*C*1*1
        fx_max = 1 / torch.sqrt(torch.square(2 * z / height) + 1) / self.wave_length  # 1*1*C*1*1
        H_filter = (torch.abs(self.fx) < fx_max) & (torch.abs(self.fy) < fy_max)  # 1*1*C*H*W

        return H_filter

    def compute_H(self, z):
        """
        计算线性传递函数H矩阵，尺寸和入射光一致

        @param z: NDCHW -> ND*1*1*1
        @return: 系统函数H
        """
        if self.H_exp is None or self.mask is None:
            # 计算ASM中的mask
            self.mask = torch.sqrt(torch.square(self.fx) + torch.square(self.fy)) < (1 / self.wave_length)  # 1*1*C*H*W

            # 计算系统函数
            # (1, D, C, 2H, 2W)
            self.H_exp = 2 * torch.pi / self.wave_length * torch.sqrt(1 - torch.square(self.fx * self.wave_length) - torch.square(self.fy * self.wave_length))

        H = torch.exp(1j * torch.mul(self.H_exp, z)) * self.mask  # (1, D, C, 2H, 2W)
        return H

    def __call__(self, u, z, norm: str = "ortho", band_limited: bool = True):
        """

        @param u: 入射复振幅场u NCHW
        @param z: 衍射距离z ND*1*1*1
        @return:
        """
        if self.back_and_forth:
            return self.back_forth_prop(u=u, z=z, norm=norm, band_limited=band_limited)

        # 输入
        # 是否有必要在fft之前使用fftshift？没必要：https://stackoverflow.com/questions/32166879/do-i-need-to-call-fftshift-before-calling-fft-or-ifft#:~:text=So%2C%20to%20answer%20your%20question,applying%20an%20ifftshift%20or%20fftshift%20.
        self.u = torch.as_tensor(u, device=self.gpu_id)  # NCHW
        if self.linear_convolution:
            self.u = image_tensor_padding(self.u)  # NCHW
        # self.U = torch.fft.fft2(torch.fft.fftshift(self.u, dim=(-2, -1)), dim=(-2, -1), norm=norm)  # NCHW
        self.U = torch.fft.fft2(self.u, dim=(-2, -1), norm=norm)  # NCHW
        self.U = self.U[:, None, :, :, :] if len(self.U.shape) == 4 else self.U  # N1CHW

        # 系统函数
        z = torch.as_tensor(z, device=self.gpu_id)
        z = z.reshape([1, -1, 1, 1, 1]) # 1D111
        H = self.compute_H(z)  # NDCHW
        if band_limited:
            H *= self.compute_H_filter(z)

        # 输出
        # self.output_field = torch.fft.ifftshift(torch.fft.ifft2(self.U * H, dim=(-2, -1), norm=norm), dim=(-2, -1))  # NDCHW
        self.output_field = torch.fft.ifft2(self.U * H, dim=(-2, -1), norm=norm)  # NDCHW
        if self.linear_convolution:
            self.output_field = crop(image=self.output_field,
                                     data_format="ndchw",
                                     roi_shape=self.slm_resolution,
                                     pad_val=None)

        return self.output_field  # NDCHW

    def serial_prop(self, u, z, norm: str = "ortho", band_limited: bool = True):
        """
        from neural 3d holography
        :param u:
        :param z:
        :param norm:
        :param band_limited:
        :return:
        """
        z_wrp = 3 * 1e-3
        u = self.__call__(u, z_wrp, norm, band_limited)
        u = self.__call__(u, z-z_wrp, norm, band_limited)
        return u

    def back_forth_prop(self, u, z, norm: str = "ortho", band_limited: bool = True):
        """
        from odak
        @param u: 入射复振幅场u NCHW
        @param z: 衍射距离z ND*1*1*1
        @return:
        """
        # 输入
        # 是否有必要在fft之前使用fftshift？没必要：https://stackoverflow.com/questions/32166879/do-i-need-to-call-fftshift-before-calling-fft-or-ifft#:~:text=So%2C%20to%20answer%20your%20question,applying%20an%20ifftshift%20or%20fftshift%20.
        self.u = torch.as_tensor(u, device=self.gpu_id)  # NCHW
        if self.linear_convolution:
            self.u = image_tensor_padding(self.u)  # NCHW
        self.U = torch.fft.fft2(self.u, dim=(-2, -1), norm=norm)  # NCHW
        self.U = self.U[:, None, :, :, :] if len(self.U.shape) == 4 else self.U  # NDCHW

        z_for_back = 0.3
        z = torch.as_tensor(z, device=self.gpu_id)
        z = z.reshape([1, -1, 1, 1, 1])

        # 系统函数
        H_forward = self.compute_H(z+z_for_back)  # NDCHW
        if band_limited:
            H_filter = self.compute_H_filter(z+z_for_back)
            H_forward = H_forward * H_filter

        # 系统函数
        H_backward = self.compute_H(-z_for_back)  # NDCHW
        if band_limited:
            H_filter = self.compute_H_filter(-z_for_back)
            H_backward = H_backward * H_filter

        H = H_forward * H_backward

        # 输出
        self.output_field = torch.fft.ifft2(self.U * H, dim=(-2, -1), norm=norm)  # NDCHW
        if self.linear_convolution:
            self.output_field = crop(image=self.output_field,
                                     data_format="ndchw",
                                     roi_shape=self.slm_resolution,
                                     pad_val=None)

        return self.output_field  # NDCHW


    def slm_resolution_setter(self, slm_resolution):
        self.slm_resolution = slm_resolution
        # 线性卷积需要填充0
        if self.linear_convolution:
            self.image_resolution = (slm_resolution[0] * 2, slm_resolution[1] * 2, self.num_color_num)
        else:
            self.image_resolution = (slm_resolution[0], slm_resolution[1], self.num_color_num)
        # 填充0之后设置图像的行数目和列数目
        self.num_rows = torch.as_tensor(self.image_resolution[0], device=self.gpu_id)
        self.num_columns = torch.as_tensor(self.image_resolution[1], device=self.gpu_id)

        # 计算fx，fy，并变成坐标点坐标, 111HW(NDCHW)
        self.fx = torch.fft.fftfreq(self.num_rows, self.pixel_pitch).to(self.gpu_id)  # 高频在中间
        self.fy = torch.fft.fftfreq(self.num_columns, self.pixel_pitch).to(self.gpu_id)
        self.fx, self.fy = torch.meshgrid(self.fx, self.fy, indexing='ij')
        self.fx = self.fx[None, None, None, ...]  # 1*1*1*H*W
        self.fy = self.fy[None, None, None, ...]  # 1*1*1*H*W

        self.H_exp = None
        self.mask = None

class Angular_Spectrum_Method_deploy:
    """
    角谱法算子实现：从纯相位SLM传播到z距离的像平面
    """

    def __init__(self,
                 wave_length,  # 波长
                 slm_resolution,  # slm分辨率
                 pixel_pitch,  # slm像素间距
                 gpu_id,
                 linear_convolution=True):
        """
        角谱法初始化工作
        当使用NCHW是，默认输出为GPU上，使用HWC时，输出在CPU上

        注意1：线性卷积我们实现卷积的方式，其中的padding zeros和cropping都是计算操作，没有实际物理意义。所以image_resolution还是最终的图像大小，
        也是空间光调制器的大小。

        :param wave_length: 1*1*C
        :param slm_resolution: (row, column)
        :param pixel_pitch: scalar
        :param device: torch.device("cuda") or torch.device("cpu")
        :param linear_convolution: 实现线性卷积而非循环卷积，即使用线性卷积需要padding zeros，最后需要cropping
        """
        # 设置参数
        self.gpu_id = gpu_id
        self.linear_convolution = linear_convolution
        self.pixel_pitch = torch.as_tensor(pixel_pitch, device=self.gpu_id, dtype=torch.float32)
        self.num_color_num = wave_length.shape[2]
        self.slm_resolution = slm_resolution
        self.H_exp = None
        self.mask = None

        # 线性卷积需要填充0
        if linear_convolution:
            self.image_resolution = (slm_resolution[0] * 2, slm_resolution[1] * 2, self.num_color_num)
        else:
            self.image_resolution = (slm_resolution[0], slm_resolution[1], self.num_color_num)
        # 填充0之后设置图像的行数目和列数目
        self.num_rows = torch.as_tensor(self.image_resolution[0], device=self.gpu_id)
        self.num_columns = torch.as_tensor(self.image_resolution[1], device=self.gpu_id)

        # 波长
        self.wave_length = torch.as_tensor(wave_length, device=self.gpu_id, dtype=torch.float32).permute(2, 0, 1)  # C*1*1
        self.wave_length = self.wave_length[None, None, ...]  # 1*1*C*1*1

        # 计算fx，fy，并变成坐标点坐标, 111HW(NDCHW)
        # f = [0, 1, ..., (n - 1) // 2, -(n // 2), ..., -1] / (d * n)
        self.fx = torch.fft.fftfreq(self.num_rows, self.pixel_pitch, device=self.gpu_id)  # 高频在中间
        self.fy = torch.fft.fftfreq(self.num_columns, self.pixel_pitch, device=self.gpu_id)
        self.fx, self.fy = torch.meshgrid(self.fx, self.fy, indexing='ij')
        self.fx = self.fx[None, None, None, ...]  # 1*1*1*H*W
        self.fy = self.fy[None, None, None, ...]  # 1*1*1*H*W

    def compute_H_filter(self, z):
        # no-shifted H filter.
        height = self.pixel_pitch * self.num_rows
        width = self.pixel_pitch * self.num_columns
        fy_max = 1 / torch.sqrt(torch.square(2 * z / width) + 1) / self.wave_length  # 1*1*C*1*1
        fx_max = 1 / torch.sqrt(torch.square(2 * z / height) + 1) / self.wave_length  # 1*1*C*1*1
        H_filter = (torch.abs(self.fx) < fx_max) & (torch.abs(self.fy) < fy_max)  # 1*1*C*H*W

        return H_filter

    def compute_H(self, z):
        """
        计算线性传递函数H矩阵，尺寸和入射光一致

        @param z: NDCHW -> ND*1*1*1
        @return: 系统函数H
        """
        # 计算ASM中的mask
        mask = torch.sqrt(torch.square(self.fx) + torch.square(self.fy)) < (1 / self.wave_length)  # 1*1*C*H*W

        # 计算系统函数
        # (1, D, C, 2H, 2W)
        H_exp = 2 * torch.pi / self.wave_length * torch.sqrt(1 - torch.square(self.fx * self.wave_length) - torch.square(self.fy * self.wave_length))

        H = torch.complex(torch.cos(H_exp * z), torch.sin(H_exp * z)) * mask  # (1, D, C, 2H, 2W)
        return H

    def __call__(self, u, z, norm: str = "ortho", band_limited: bool = True):
        """

        @param u: 入射复振幅场u NCHW
        @param z: 衍射距离z ND*1*1*1
        @return:
        """
        # 输入
        # 是否有必要在fft之前使用fftshift？没必要：https://stackoverflow.com/questions/32166879/do-i-need-to-call-fftshift-before-calling-fft-or-ifft#:~:text=So%2C%20to%20answer%20your%20question,applying%20an%20ifftshift%20or%20fftshift%20.
        u = image_tensor_padding_deploy(u)  # NCHW
        U = torch.fft.fftn(u, dim=(2, 3), norm=norm)  # NCHW
        U_real = torch.real(U)[:, None]
        U_imag = torch.imag(U)[:, None]
        U = torch.complex(U_real, U_imag)
        # U = U[:, None, :, :, :] if len(U.shape) == 4 else U  # N1CHW

        # 系统函数
        z = z.reshape([1, -1, 1, 1, 1]) # 1D111
        H = self.compute_H(z)  # NDCHW
        H *= self.compute_H_filter(z)

        # 输出
        output_field = torch.fft.ifftn(U * H, dim=(-2, -1), norm=norm)  # NDCHW
        output_field = crop_deploy(image=output_field,
                                 roi_shape=self.slm_resolution,)

        return output_field  # NDCHW

    def serial_prop(self, u, z, norm: str = "ortho", band_limited: bool = True):
        """
        from neural 3d holography
        :param u:
        :param z:
        :param norm:
        :param band_limited:
        :return:
        """
        z_wrp = 3 * 1e-3
        u = self.__call__(u, z_wrp, norm, band_limited)
        u = self.__call__(u, z-z_wrp, norm, band_limited)
        return u

    def back_forth_prop(self, u, z, norm: str = "ortho", band_limited: bool = True):
        """
        from odak
        @param u: 入射复振幅场u NCHW
        @param z: 衍射距离z ND*1*1*1
        @return:
        """
        # 输入
        # 是否有必要在fft之前使用fftshift？没必要：https://stackoverflow.com/questions/32166879/do-i-need-to-call-fftshift-before-calling-fft-or-ifft#:~:text=So%2C%20to%20answer%20your%20question,applying%20an%20ifftshift%20or%20fftshift%20.
        self.u = torch.as_tensor(u, device=self.gpu_id)  # NCHW
        if self.linear_convolution:
            self.u = image_tensor_padding(self.u)  # NCHW
        self.U = torch.fft.fft2(self.u, dim=(-2, -1), norm=norm)  # NCHW
        self.U = self.U[:, None, :, :, :] if len(self.U.shape) == 4 else self.U  # NDCHW

        z_for_back = 0.3
        z = torch.as_tensor(z, device=self.gpu_id)
        z = z.reshape([1, -1, 1, 1, 1])

        # 系统函数
        H_forward = self.compute_H(z+z_for_back)  # NDCHW
        if band_limited:
            H_filter = self.compute_H_filter(z+z_for_back)
            H_forward = H_forward * H_filter

        # 系统函数
        H_backward = self.compute_H(-z_for_back)  # NDCHW
        if band_limited:
            H_filter = self.compute_H_filter(-z_for_back)
            H_backward = H_backward * H_filter

        H = H_forward * H_backward

        # 输出
        self.output_field = torch.fft.ifft2(self.U * H, dim=(-2, -1), norm=norm)  # NDCHW
        if self.linear_convolution:
            self.output_field = crop(image=self.output_field,
                                     data_format="ndchw",
                                     roi_shape=self.slm_resolution,
                                     pad_val=None)

        return self.output_field  # NDCHW


    def slm_resolution_setter(self, slm_resolution):
        self.slm_resolution = slm_resolution
        # 线性卷积需要填充0
        if self.linear_convolution:
            self.image_resolution = (slm_resolution[0] * 2, slm_resolution[1] * 2, self.num_color_num)
        else:
            self.image_resolution = (slm_resolution[0], slm_resolution[1], self.num_color_num)
        # 填充0之后设置图像的行数目和列数目
        self.num_rows = torch.as_tensor(self.image_resolution[0], device=self.gpu_id)
        self.num_columns = torch.as_tensor(self.image_resolution[1], device=self.gpu_id)

        # 计算fx，fy，并变成坐标点坐标, 111HW(NDCHW)
        self.fx = torch.fft.fftfreq(self.num_rows, self.pixel_pitch).to(self.gpu_id)  # 高频在中间
        self.fy = torch.fft.fftfreq(self.num_columns, self.pixel_pitch).to(self.gpu_id)
        self.fx, self.fy = torch.meshgrid(self.fx, self.fy, indexing='ij')
        self.fx = self.fx[None, None, None, ...]  # 1*1*1*H*W
        self.fy = self.fy[None, None, None, ...]  # 1*1*1*H*W

        self.H_exp = None
        self.mask = None


def compare_NHandMine():
    import torch.nn as nn
    WAVE_LENGTH_COLOR_R, WAVE_LENGTH_COLOR_G, WAVE_LENGTH_COLOR_B = 638*1e-9, 520*1e-9, 450*1e-9
    PIXEL_PITCH = 6.4*1e-6
    pixel_pitch = PIXEL_PITCH  # pixel pitch
    wavelength = np.array([[[WAVE_LENGTH_COLOR_R,
                             WAVE_LENGTH_COLOR_G,
                             WAVE_LENGTH_COLOR_B]]])
    def propagation_ASM(u_in, feature_size, wavelength, z, linear_conv=True,
                        padtype='zero', return_H=False, precomped_H=None,
                        return_H_exp=False, precomped_H_exp=None,
                        dtype=torch.float32):
        """Propagates the input field using the angular spectrum method

        Inputs
        ------
        u_in: PyTorch Complex tensor (torch.cfloat) of size (num_images, 1, height, width) -- updated with PyTorch 1.7.0
        feature_size: (height, width) of individual holographic features in m
        wavelength: wavelength in m
        z: propagation distance
        linear_conv: if True, pad the input to obtain a linear convolution
        padtype: 'zero' to pad with zeros, 'median' to pad with median of u_in's
            amplitude
        return_H[_exp]: used for precomputing H or H_exp, ends the computation early
            and returns the desired variable
        precomped_H[_exp]: the precomputed value for H or H_exp
        dtype: torch dtype for computation at different precision

        Output
        ------
        tensor of size (num_images, 1, height, width, 2)
        """

        def rect_to_polar(real, imag):
            """Converts the rectangular complex representation to polar"""
            mag = torch.pow(real ** 2 + imag ** 2, 0.5)
            ang = torch.atan2(imag, real)
            return mag, ang

        def roll_torch(tensor, shift, axis):
            """implements numpy roll() or Matlab circshift() functions for tensors"""
            if shift == 0:
                return tensor

            if axis < 0:
                axis += tensor.dim()

            dim_size = tensor.size(axis)
            after_start = dim_size - shift
            if shift < 0:
                after_start = -shift
                shift = dim_size - abs(shift)

            before = tensor.narrow(axis, 0, dim_size - shift)
            after = tensor.narrow(axis, after_start, shift)
            return torch.cat([after, before], axis)

        def pad_stacked_complex(field, pad_width, padval=0, mode='constant'):
            """Helper for pad_image() that pads a real padval in a complex-aware manner"""
            if padval == 0:
                pad_width = (0, 0, *pad_width)  # add 0 padding for stacked_complex dimension
                return nn.functional.pad(field, pad_width, mode=mode)
            else:
                if isinstance(padval, torch.Tensor):
                    padval = padval.item()

                real, imag = field[..., 0], field[..., 1]
                real = nn.functional.pad(real, pad_width, mode=mode, value=padval)
                imag = nn.functional.pad(imag, pad_width, mode=mode, value=0)
                return torch.stack((real, imag), -1)

        def pad_image(field, target_shape, pytorch=True, stacked_complex=True, padval=0, mode='constant'):
            """Pads a 2D complex field up to target_shape in size

            Padding is done such that when used with crop_image(), odd and even dimensions are
            handled correctly to properly undo the padding.

            field: the field to be padded. May have as many leading dimensions as necessary
                (e.g., batch or channel dimensions)
            target_shape: the 2D target output dimensions. If any dimensions are smaller
                than field, no padding is applied
            pytorch: if True, uses torch functions, if False, uses numpy
            stacked_complex: for pytorch=True, indicates that field has a final dimension
                representing real and imag
            padval: the real number value to pad by
            mode: padding mode for numpy or torch
            """
            if pytorch:
                if stacked_complex:
                    size_diff = np.array(target_shape) - np.array(field.shape[-3:-1])
                    odd_dim = np.array(field.shape[-3:-1]) % 2
                else:
                    size_diff = np.array(target_shape) - np.array(field.shape[-2:])
                    odd_dim = np.array(field.shape[-2:]) % 2
            else:
                size_diff = np.array(target_shape) - np.array(field.shape[-2:])
                odd_dim = np.array(field.shape[-2:]) % 2

            # pad the dimensions that need to increase in size
            if (size_diff > 0).any():
                pad_total = np.maximum(size_diff, 0)
                pad_front = (pad_total + odd_dim) // 2
                pad_end = (pad_total + 1 - odd_dim) // 2

                if pytorch:
                    pad_axes = [int(p)  # convert from np.int64
                                for tple in zip(pad_front[::-1], pad_end[::-1])
                                for p in tple]
                    if stacked_complex:
                        return pad_stacked_complex(field, pad_axes, mode=mode, padval=padval)
                    else:
                        return nn.functional.pad(field, pad_axes, mode=mode, value=padval)
                else:
                    leading_dims = field.ndim - 2  # only pad the last two dims
                    if leading_dims > 0:
                        pad_front = np.concatenate(([0] * leading_dims, pad_front))
                        pad_end = np.concatenate(([0] * leading_dims, pad_end))
                    return np.pad(field, tuple(zip(pad_front, pad_end)), mode,
                                  constant_values=padval)
            else:
                return field

        def crop_image(field, target_shape, pytorch=True, stacked_complex=True):
            """Crops a 2D field, see pad_image() for details

            No cropping is done if target_shape is already smaller than field
            """
            if target_shape is None:
                return field

            if pytorch:
                if stacked_complex:
                    size_diff = np.array(field.shape[-3:-1]) - np.array(target_shape)
                    odd_dim = np.array(field.shape[-3:-1]) % 2
                else:
                    size_diff = np.array(field.shape[-2:]) - np.array(target_shape)
                    odd_dim = np.array(field.shape[-2:]) % 2
            else:
                size_diff = np.array(field.shape[-2:]) - np.array(target_shape)
                odd_dim = np.array(field.shape[-2:]) % 2

            # crop dimensions that need to decrease in size
            if (size_diff > 0).any():
                crop_total = np.maximum(size_diff, 0)
                crop_front = (crop_total + 1 - odd_dim) // 2
                crop_end = (crop_total + odd_dim) // 2

                crop_slices = [slice(int(f), int(-e) if e else None)
                               for f, e in zip(crop_front, crop_end)]
                if pytorch and stacked_complex:
                    return field[(..., *crop_slices, slice(None))]
                else:
                    return field[(..., *crop_slices)]
            else:
                return field

        def ifftshift(tensor):
            """ifftshift for tensors of dimensions [minibatch_size, num_channels, height, width, 2]

            shifts the width and heights
            """
            size = tensor.size()
            tensor_shifted = roll_torch(tensor, -math.floor(size[2] / 2.0), 2)
            tensor_shifted = roll_torch(tensor_shifted, -math.floor(size[3] / 2.0), 3)
            return tensor_shifted

        def polar_to_rect(mag, ang):
            """Converts the polar complex representation to rectangular"""
            real = mag * torch.cos(ang)
            imag = mag * torch.sin(ang)
            return real, imag

        def fftshift(tensor):
            """fftshift for tensors of dimensions [minibatch_size, num_channels, height, width, 2]

            shifts the width and heights
            """
            size = tensor.size()
            tensor_shifted = roll_torch(tensor, math.floor(size[2] / 2.0), 2)
            tensor_shifted = roll_torch(tensor_shifted, math.floor(size[3] / 2.0), 3)
            return tensor_shifted

        if linear_conv:
            # preprocess with padding for linear conv.
            input_resolution = u_in.size()[-2:]
            conv_size = [i * 2 for i in input_resolution]
            if padtype == 'zero':
                padval = 0
            elif padtype == 'median':
                padval = torch.median(torch.pow((u_in ** 2).sum(-1), 0.5))
            u_in = pad_image(u_in, conv_size, padval=padval, stacked_complex=False)

        if precomped_H is None and precomped_H_exp is None:
            # resolution of input field, should be: (num_images, num_channels, height, width, 2)
            field_resolution = u_in.size()

            # number of pixels
            num_y, num_x = field_resolution[3], field_resolution[2]

            # sampling inteval size
            dy, dx = feature_size

            # size of the field
            y, x = (dy * float(num_y), dx * float(num_x))

            # frequency coordinates sampling
            # fy = np.linspace(-1 / (2 * dy) + 0.5 / (2 * y), 1 / (2 * dy) - 0.5 / (2 * y), num_y)
            # fx = np.linspace(-1 / (2 * dx) + 0.5 / (2 * x), 1 / (2 * dx) - 0.5 / (2 * x), num_x)

            fy = torch.fft.fftfreq(num_y, dy)
            fx = torch.fft.fftfreq(num_x, dx)


            # momentum/reciprocal space
            FX, FY = torch.meshgrid(fx, fy, indexing="ij")

            # transfer function in numpy (omit distance)
            HH = 2 * torch.pi * torch.sqrt(1 / wavelength ** 2 - (FX ** 2 + FY ** 2))

            # create tensor & upload to device (GPU)
            H_exp = torch.tensor(HH, dtype=dtype).to(u_in.device)

            ###
            # here one may iterate over multiple distances, once H_exp is uploaded on GPU

            # reshape tensor and multiply
            H_exp = torch.reshape(H_exp, (1, 1, *H_exp.size()))

        # handle loading the precomputed H_exp value, or saving it for later runs
        elif precomped_H_exp is not None:
            H_exp = precomped_H_exp

        if precomped_H is None:
            # multiply by distance
            H = torch.exp(1j*H_exp*z)
            # H_exp = torch.mul(H_exp, z)
            #
            # # band-limited ASM - Matsushima et al. (2009)
            # fy_max = 1 / np.sqrt((2 * z * (1 / y))**2 + 1) / wavelength
            # fx_max = 1 / np.sqrt((2 * z * (1 / x))**2 + 1) / wavelength
            # H_filter = torch.tensor(((torch.abs(FX) < fx_max) & (torch.abs(FY) < fy_max)).to(torch.uint8), dtype=dtype)
            #
            # # get real/img components
            # H_real, H_imag = polar_to_rect(H_filter.to(u_in.device), H_exp)
            #
            # H = torch.stack((H_real, H_imag), 4)
            # # H = ifftshift(H)
            # H = torch.view_as_complex(H)
        else:
            H = precomped_H

        # return for use later as precomputed inputs
        if return_H_exp:
            return H_exp
        if return_H:
            return H

        # For who cannot use Pytorch 1.7.0 and its Complex tensors support:
        # # angular spectrum
        # U1 = torch.fft(utils.ifftshift(u_in), 2, True)
        #
        # # convolution of the system
        # U2 = utils.mul_complex(H, U1)
        #
        # # Fourier transform of the convolution to the observation plane
        # u_out = utils.fftshift(torch.ifft(U2, 2, True))

        U1 = torch.fft.fft2(ifftshift(u_in), dim=(-2, -1), norm='ortho')

        U2 = H * U1
        a = H.numpy()

        u_out = fftshift(torch.fft.ifft2(U2, dim=(-2, -1), norm='ortho'))

        if linear_conv:
            # return utils.crop_image(u_out, input_resolution) # using stacked version
            return crop_image(u_out, input_resolution, pytorch=True, stacked_complex=False)  # using complex tensor
        else:
            return u_out

    u_in_np = np.random.random((1, 1, 1080, 1920))
    u_in_torch = torch.from_numpy(u_in_np)
    z = 0.2
    pixel_pitch = PIXEL_PITCH  # pixel pitch
    wavelength = np.array([[[WAVE_LENGTH_COLOR_G]]])
    propagator = Angular_Spectrum_Method(wave_length=wavelength,
                                         slm_resolution=(1080, 1920),   #  (row, column)
                                         pixel_pitch=pixel_pitch,
                                         gpu_id="cpu",
                                         linear_convolution=True)
    result_mine = np.abs(propagator(u_in_torch, z=z)[0, 0, 0, ...].numpy())    # N1HW
    result_NH = np.abs(propagation_ASM(u_in_torch, feature_size=(pixel_pitch, pixel_pitch), wavelength=WAVE_LENGTH_COLOR_G, z=z).numpy())[0, 0]
    plt.imshow(result_mine)
    plt.show()

    plt.imshow(result_NH)
    plt.show()

    a = np.abs(result_mine-result_NH)
    plt.imshow(a)
    plt.show()
    print(np.allclose(result_NH, result_mine))
    pass


def rgb_to_yuv422(rgb):
    device = rgb.device
    r = rgb[:, :, 0, ...]  # NDHW
    g = rgb[:, :, 1, ...]  # NDHW
    b = rgb[:, :, 2, ...]  # NDHW

    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.169 * r - 0.331 * g + 0.500 * b + 128
    v = 0.500 * r - 0.419 * g - 0.081 * b + 128

    n, d, c, h, w = rgb.shape

    # Convert YUV to YUV422 by subsampling the U and V channels
    yuv422 = torch.zeros((n, d, 2, h, w), device=device)
    yuv422[:, :, 0, ...] = y
    yuv422[:, :, 1, ::2, ::] = u[:, :, ::2, ::]
    yuv422[:, :, 1, 1::2, ::] = v[:, :, 1::2, ::]

    return yuv422


def yuv422_to_rgb(yuv422):
    y = yuv422[:, :, 0, None, ...]  # ND1HW
    device = yuv422.device
    u = torch.zeros_like(y, device=device)  # ND1HW
    u[..., ::2, ::] = yuv422[..., 1, None, ::2, ::]
    u[..., 1::2, ::] = yuv422[..., 1, None, ::2, ::]
    v = torch.zeros_like(y, device=device)  # ND1HW
    v[..., ::2, ::] = yuv422[..., 1, None, 1::2, ::]
    v[..., 1::2, ::] = yuv422[..., 1, None, 1::2, ::]

    r = y + 1.403 * v - 1.403 * 128
    g = y - 0.343 * u - 0.714 * v + 0.343 * 128 + 0.714 * 128
    b = y + 1.77 * u - 128 * 1.77
    rgb = torch.concatenate([r, g, b], dim=2)

    return rgb


def resize_crop(img:torch.Tensor or np.ndarray, target_size:tuple or list, data_format="nchw", position="C"):
    assert data_format.upper() in ["NCHW", "HWC", "CHW"]
    h, w = 0, 0
    if "CHW" in data_format.upper():
        h, w = img.shape[-2:]
    elif data_format.upper() == "HWC":
        h, w = img.shape[:2]
    h_t, w_t = target_size

    ratio_h, ratio_w = h_t/h, w_t/w
    if ratio_h == ratio_w == 1:
        return img

    ratio = ratio_h if ratio_h > ratio_w else ratio_w
    if isinstance(img, torch.Tensor) and "CHW" in data_format.upper():
        resized_img = visionF.resize(img, [int(ratio*h), int(ratio*w)])
    elif isinstance(img, np.ndarray) and data_format.upper() == "HWC":
        resized_img = cv2.resize(img, [int(ratio*w), int(ratio*h)])
    else:
        raise NotImplementedError

    resized_cropped_img = crop(resized_img, data_format, target_size, position=position)
    return resized_cropped_img


def norm(img: np.ndarray or torch.Tensor, data_format="nchw"):
    if "CHW" in data_format.upper():
        if isinstance(img, torch.Tensor):
            return (img-torch.amin(img, (-2, -1), True))/(torch.amax(img, (-2, -1), True)-torch.amin(img, (-2, -1), True)+1e-6)
        elif isinstance(img, np.ndarray):
            return (img-img.min((-2, -1), keepdims=True))/(img.max((-2, -1), keepdims=True)-img.min((-2, -1), keepdims=True)+1e-6)
        else:
            raise NotImplementedError
    elif data_format.upper() == "HWC":
        if isinstance(img, torch.Tensor):
            return (img-torch.amin(img, (0, 1), True))/(torch.amax(img, (0, 1), True)-torch.amin(img, (0, 1), True)+1e-6)
        elif isinstance(img, np.ndarray):
            return (img-img.min((0, 1), keepdims=True))/(img.max((0, 1), keepdims=True)-img.min((0, 1), keepdims=True)+1e-6)
        else:
            raise NotImplementedError
    else:
        raise NotImplementedError


def seed_torch(seed=1029):
    random.seed(seed)   # Python的随机性
    np.random.seed(seed)   # numpy的随机性
    torch.manual_seed(seed)   # torch的CPU随机性，为CPU设置随机种子
    torch.cuda.manual_seed(seed)   # torch的GPU随机性，为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.   torch的GPU随机性，为所有GPU设置随机种子


def toSave(data):
    """from tensor float 0-1 to ndarray int {0, 1, ..., 255}"""
    data = data*255.
    if isinstance(data, torch.Tensor):
        if not data.is_cpu:
            data = data.cpu()
        data = torch.clip(data.round(), 0, 255).type(torch.uint8).numpy()
    elif isinstance(data, np.ndarray):
        data = np.clip(data.round(), 0, 255).astype(np.uint8)
    else:
        raise NotImplementedError
    return data

# a = np.random.rand(512, 512, 3)*255
# target_size = (1024, 1024)
# b = resize_crop(a, target_size, data_format="hwc")
# cv2.imwrite("../../../rgbd-test-small/tmp_rgb/resize.png", b)
# # b = image_tensor_padding(torch.from_numpy(a), data_format="HWC", pad_factor=2, pad_var=0)
# # c = crop(b, roi_shape=(1024, 1024), data_format="HWC").numpy()
# # assert a.all() == c.all()
# pass


if __name__ == "__main__":
    # Evaluate the tensorholography v1
    def Anti_aliasing_double_phase_coding(u, kernel_size=(5, 5), sigma=0.5):
        device = torch.get_device(u)
        # make sure that kernel size is odd
        for i in kernel_size:
            if i % 2 == 0:
                raise Exception("Kernel size should be odd!")

        m, n = [(i - 1) / 2 for i in kernel_size]
        x, y = np.ogrid[-m:m + 1, -n:n + 1]
        x, y = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
        gaussian_kernel = torch.exp(-1 * (x ** 2 + y ** 2) / (2 * sigma ** 2))
        # gaussian_kernel[gaussian_kernel < np.finfo(gaussian_kernel.dtype).eps*gaussian_kernel.max()] = 0
        summation = torch.sum(gaussian_kernel)
        if summation != 0:
            gaussian_kernel = gaussian_kernel / summation
        gaussian_kernel = gaussian_kernel[:, :, None, None].repeat(1, 1, 3, 1).permute(2, 3, 0,
                                                                                       1)  # output_channels input_channels/groups HW
        gaussian_kernel = gaussian_kernel.to(torch.float32)

        u_real = torch.real(u).to(torch.float32)  # NCHW
        u_real = F.conv2d(u_real, gaussian_kernel, stride=(1, 1), padding="same", groups=3)
        u_imag = torch.imag(u).to(torch.float32)
        u_imag = F.conv2d(u_imag, gaussian_kernel, stride=(1, 1), padding="same", groups=3)
        u_filtered = torch.complex(u_real, u_imag)

        phase = double_phase_coding(u_filtered)
        return phase


    # import torch
    # import torch.nn.functional as F
    # import numpy as np

    def aadpm(cpx,
              propagator=None,
              depth_shift=0,
              adaptive_phs_shift=False,
              num_channels=3,
              sigma=0.7,
              kernel_width=3,
              phs_max=[2 * np.pi] * 3,
              amp_max=None,
              clamp=False,
              normalize=False,
              wavelength=[0.000450, 0.000520, 0.000638]):
        """
        Anti-aliasing double phase method in PyTorch.
        """

        def np_gaussian(shape=(5, 5), sigma=0.5, num_channels=3):
            """
            Generate a 2D Gaussian kernel in PyTorch format for depthwise convolution.
            """
            m, n = [(ss - 1.) / 2. for ss in shape]
            y, x = np.ogrid[-m:m + 1, -n:n + 1]
            h = np.exp(-(x * x + y * y) / (2. * sigma * sigma))
            h[h < np.finfo(h.dtype).eps * h.max()] = 0
            h /= h.sum()

            # Reshape to PyTorch-compatible format: [num_channels, 1, H, W]
            h = h[np.newaxis, np.newaxis, :, :]  # Add batch and channel dimensions
            h = np.repeat(h, num_channels, axis=0)  # Duplicate for each output channel

            return h

        def wrap_phs(phs_only, phs_max=[2 * torch.pi] * 3, adaptive_phs_shift=False):
            """
            Wrap the phase values to the specified range.
            """
            phs_only = phs_only + (torch.tensor(phs_max).to(phs_only.device).view(1, -1, 1, 1) / 2.0)
            phs_only = torch.where(phs_only < 0, phs_only + 2.0 * np.pi, phs_only)
            phs_only = torch.where(phs_only > torch.tensor(phs_max).to(phs_only.device).view(1, -1, 1, 1),
                                   phs_only - 2.0 * np.pi,
                                   phs_only)
            return phs_only

        # Shift the hologram to hologram plane
        if depth_shift != 0:
            wavelengths = torch.tensor(wavelength).view(1, num_channels, 1, 1).to(cpx.device)
            cpx = propagator(cpx, depth_shift)[:, 0, ...] * torch.exp(-2j * np.pi * depth_shift / wavelengths)

        # Apply pre-blur
        if sigma > 0.0:
            # Generate Gaussian kernel and convert to a PyTorch tensor
            blur_kernel = torch.tensor(
                np_gaussian([kernel_width, kernel_width], sigma, num_channels=num_channels),
                dtype=torch.float64
            ).to(cpx.device)

            # Apply depthwise convolution for real and imaginary parts
            cpx_imag = F.conv2d(
                cpx.imag, blur_kernel, stride=1, padding=kernel_width // 2, groups=num_channels
            )
            cpx_real = F.conv2d(
                cpx.real, blur_kernel, stride=1, padding=kernel_width // 2, groups=num_channels
            )
            cpx = torch.complex(cpx_real, cpx_imag)

        amp = torch.abs(cpx)
        phs = torch.angle(cpx)

        # Normalize amplitude
        if amp_max is None:
            amp_max = amp.max() + 1e-6
        amp = amp / amp_max

        # Clamp maximum value to 1.0
        if clamp:
            amp = torch.clamp(amp, max=1.0 - 1e-6)

        # Center phase for each color channel
        phs_zero_mean = phs - phs.mean(dim=[2, 3], keepdim=True)

        # Compute two phase maps
        phs_offset = torch.acos(amp)
        phs_low = phs_zero_mean - phs_offset
        phs_high = phs_zero_mean + phs_offset

        # Arrange in checkerboard pattern
        phs_1_1 = phs_low[:, :, 0::2, 0::2]
        phs_1_2 = phs_high[:, :, 0::2, 1::2]
        phs_2_1 = phs_high[:, :, 1::2, 0::2]
        phs_2_2 = phs_low[:, :, 1::2, 1::2]
        phs_only = torch.cat([phs_1_1, phs_1_2, phs_2_1, phs_2_2], dim=1)
        phs_only = F.pixel_shuffle(phs_only, 2)

        if phs_max is not None:
            phs_only = wrap_phs(phs_only, phs_max=phs_max, adaptive_phs_shift=adaptive_phs_shift)

        if normalize:
            phs_max_4d = torch.tensor(phs_max).view(1, num_channels, 1, 1).to(phs_only.device)
            phs_only = phs_only / phs_max_4d

        # return phs_only, amp_max
        return amp_max*torch.exp(1j*phs_only)


    def double_phase_coding(u):
        """
        cheeseboard method coding for converting a complex hologram to a phase-only hologram
        @param u: complex-valued matrix in NCHW
        @return: complex-valued matrix in  NCHW
        """
        u_amplitude = torch.abs(u)  # NCHW
        u_max = torch.amax(u_amplitude, dim=(2, 3), keepdim=True)  # NC11
        u_amplitude = u_amplitude / (u_max + 1e-6)  # NCHW, normalization to 0-1
        u_phase = torch.angle(u)  # NCHW, -pi~pi
        u_phase = u_phase - torch.mean(u_phase, dim=(2, 3), keepdim=True)  # NCHW

        # double phase coding(chess board encoding)
        phase1 = u_phase + torch.acos(u_amplitude)  # NCHW
        phase2 = u_phase - torch.acos(u_amplitude)  # NCHW
        phase = phase1  # NCHW
        phase[..., ::2, 1::2] = phase2[..., ::2, 1::2]  # NCHW
        phase[..., 1::2, ::2] = phase2[..., 1::2, ::2]  # NCHW

        # phase = tf_wrap_phs(phase, phs_max=[2*np.pi]*3, adaptive_phs_shift=False)
        return u_max*torch.exp(1j*phase)  # NCHW, 0~2pi

    # Device configuration
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

    depth_mid = 200

    # angular spectrum propagator
    WAVE_LENGTH_COLOR_R, WAVE_LENGTH_COLOR_G, WAVE_LENGTH_COLOR_B = 638 * 1e-6, 520 * 1e-6, 450 * 1e-6
    pixel_pitch = 6.4 * 1e-3
    color = "rgb"
    color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
    C = 1 if color.lower() in ["r", "g", "b"] else 3  # process each channel separately
    color_index = color_index_dic[color.lower()]
    wavelength = np.array([[[WAVE_LENGTH_COLOR_R,
                             WAVE_LENGTH_COLOR_G,
                             WAVE_LENGTH_COLOR_B]]])  # 11C
    if color_index in [0, 1, 2]:
        wavelength = wavelength[..., color_index, None]
    else:
        wavelength = wavelength[..., color_index]

    # wavelength = np.array([[[WAVE_LENGTH_COLOR_G]]])
    propagator = Angular_Spectrum_Method(wave_length=wavelength,
                                         slm_resolution=(1024, 1024),  #  (row, column)
                                         pixel_pitch=pixel_pitch,
                                         gpu_id=device,
                                         linear_convolution=True)

    # rec dir and hologram dir
    # rec_dir = f"./results/PSNR_SSIM_Qua/tensorholographyv1-results/rgb"
    # hologram_dir = f"./results/PSNR_SSIM_Qua/tensorholographyv1-results/holograms"
    rec_dir = f"./results/tensorholographyv1-results/rgb"
    hologram_dir = f"./results/tensorholographyv1-results/holograms"

    # th_dir = "./results/PSNR_SSIM_Qua/tensorholographyv1"
    th_dir = "./results/tensorholographyv1"
    dir_list = os.listdir(th_dir)
    for scene_dir in dir_list:
        if not os.path.isdir(os.path.join(th_dir, scene_dir)):
            continue

        # Create hologram and rec dirs
        if not os.path.exists(rec_dir+f"/{scene_dir}"):
            os.makedirs(rec_dir+f"/{scene_dir}")
        if not os.path.exists(hologram_dir+f"/{scene_dir}"):
            os.makedirs(hologram_dir+f"/{scene_dir}")

        # Read complex hologram and generate complex field
        mid_amp = torch.from_numpy(cv2.imread(os.path.join(th_dir, scene_dir, "amp.png"), -1)[..., ::-1]/255).to(device)
        mid_phs = torch.from_numpy((cv2.imread(os.path.join(th_dir, scene_dir, "phs.png"), -1)[..., ::-1]/255-0.5) * 2 * np.pi).to(device)
        mid_field = (mid_amp * torch.exp(1j * mid_phs))[..., None].permute(3, 2, 0, 1)   # NCHW

        # Back propagation and double phase encoding
        cpx_slm = propagator(mid_field, -depth_mid, band_limited=True)[:, 0, ...]  # NCHW
        # field_slm = double_phase_coding(cpx_slm)
        field_slm = Anti_aliasing_double_phase_coding(cpx_slm)
        # field_slm = aadpm(cpx=mid_field, propagator=propagator, depth_shift=-depth_mid)

        # Write phase only hologram
        hologram = toSave(torch.angle(field_slm[0, ].permute(1, 2, 0))%(2*torch.pi)/(2*torch.pi))[..., ::-1]    # HWC, BGR
        tmp_Flag = cv2.imwrite(hologram_dir+f"/{scene_dir}/{scene_dir}_hologram.png", hologram)
        print(f"Writing phase only hologram {tmp_Flag}.")

        # Focal reconstruction
        # # case 1 for visualization
        # # rec_dir = f"./results/tensorholographyv1-results/rgb"
        # # hologram_dir = f"./results/tensorholographyv1-results/holograms"
        # # th_dir = "./results/tensorholographyv1"
        # focal = []
        # num_depth = 60
        # for i in range(num_depth):
        #     distance = depth_mid-3+i/num_depth*6
        #     rec = propagator(field_slm, distance, band_limited=True)[0, 0, ...].permute(1, 2, 0).cpu().abs().numpy()[..., ::-1]*255 # HWC
        #     rec = np.clip(rec, 0, 255).astype(np.uint8)
        #     focal.append(np.clip(rec[..., ::-1], 0, 255))
        #     cv2.imwrite(rec_dir+f"/{scene_dir}/{scene_dir}_{distance:.3f}.png", rec)
        # imageio.mimsave(rec_dir+f"/{scene_dir}/{scene_dir}_focal.mp4", focal, fps=8)
        # print(scene_dir+" done\n")

        # case 2 for qualitative results, make the following changes
        # rec_dir = f"./results/PSNR_SSIM_Qua/tensorholographyv1-results/rgb"
        # hologram_dir = f"./results/PSNR_SSIM_Qua/tensorholographyv1-results/holograms"
        # th_dir = "./results/PSNR_SSIM_Qua/tensorholographyv1"
        focal = []
        num_depth = 8
        depth = np.linspace(start=3 + depth_mid, stop=-3 + depth_mid, num=num_depth, dtype=np.float32)
        for i in range(num_depth):
            distance = depth[i]
            rec = propagator(field_slm, distance, band_limited=True)[0, 0, ...].permute(1, 2, 0).cpu().abs().numpy()[..., ::-1]*255 # HWC
            rec = np.clip(rec, 0, 255).astype(np.uint8)
            focal.append(np.clip(rec[..., ::-1], 0, 255))
            # cv2.imwrite(rec_dir+f"/{scene_dir}/{scene_dir}_{distance:.3f}.png", rec)
            cv2.imwrite(rec_dir+f"/{scene_dir}/{scene_dir}_{i}.png", rec)
        imageio.mimsave(rec_dir+f"/{scene_dir}/{scene_dir}_focal.mp4", focal, fps=8)
        print(scene_dir+" done\n")

    # phase_only = torch.from_numpy(cv2.imread("phase_only.png", -1)[..., ::-1]/255 * 2 * np.pi)
    # field_slm = torch.exp(1j * phase_only)[..., None].permute(3, 2, 0, 1)   # NCHW
    # rec = propagator(field_slm, -200, band_limited=True)[0, 0, ...].permute(1, 2, 0).cpu().abs().numpy()[..., ::-1]*255 # HWC
    # cv2.imwrite("rec.png", rec)

    # a = propagator.compute_H_filter(300)[0, 0, 0, ...].cpu().numpy()
    # cv2.imwrite("a.png", np.int32(a)*255)
    # img = cv2.imread("img.png", -1)[..., :3]/255.
    # img = impad([2048, 2048], img, "HWC")
    #
    # img_fft = np.fft.fft2(img, axes=(0, 1)) * a[..., None]
    # cv2.imwrite("img_fft.png", np.log(np.abs(img_fft)+1)/np.max(np.log(np.abs(img_fft)+1)))
    # img_filtered = np.abs(np.fft.ifft2(img_fft * a[..., None], axes=(0, 1)))
    # img_filtered = crop(img_filtered, "HWC", (1024, 1024))
    # cv2.imwrite("img_filtered.png", img_filtered*255)
    # pass

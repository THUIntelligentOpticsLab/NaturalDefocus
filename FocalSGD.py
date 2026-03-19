import matplotlib.pyplot as plt
import torch
import cv2
import numpy as np
import os

import tqdm
import wandb
import odak
import torch.nn.functional as F
import imageio
from util import impad, toSave, psnr_tensor, ssim_tensor

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

def image_tensor_padding(image, data_format="nchw", pad_factor=2, pad_var=0):
    """
    将原图像以pad_var填充为原来的pad_factor倍
    :param image: tensor image
    :param data_format:HWC or NCHW
    :param pad_factor:
    :param pad_var:
    :return:
    """
    if not torch.is_tensor(image):
        raise Exception("Padding only for tensor")

    img_resolution = image.shape

    if data_format.upper() == "HWC":
        # M为行，N为列
        M = img_resolution[0]
        pad_M = int((pad_factor - 1) * M / 2)
        N = img_resolution[1]
        pad_N = int((pad_factor - 1) * N / 2)

        # image = np.pad(image, ((pad_M, pad_M), (pad_N, pad_N), (0, 0)), 'constant', constant_values=(pad_var,
        # pad_var))
        image = torch.nn.functional.pad(image, (0, 0, pad_N, pad_N, pad_M, pad_M), mode="constant", value=pad_var)
    elif data_format.upper() == "NCHW":
        # M为行，N为列
        M = img_resolution[-2]
        pad_M = int((pad_factor - 1) * M / 2)
        N = img_resolution[-1]
        pad_N = int((pad_factor - 1) * N / 2)

        # image = np.pad(image, ((0, 0), (0, 0), (pad_M, pad_M), (pad_N, pad_N)), 'constant', constant_values=((None,
        # None), (None, None), (pad_var, pad_var), (pad_var, pad_var)))
        image = torch.nn.functional.pad(image, (pad_N, pad_N, pad_M, pad_M), mode="constant", value=pad_var)

    return image  # same as the input shape


def crop(image,
         data_format="hwc",
         roi_shape=(1080, 1920),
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
    data_format = data_format.upper()
    img_resolution = image.shape

    # get the target shape and the image shape
    H_target = roi_shape[0]
    W_target = roi_shape[1]
    if data_format == "HWC":
        H = img_resolution[0]
        W = img_resolution[1]
    elif "CHW" in data_format:
        # NCHW or NDCHW
        H = img_resolution[3] if data_format == "NDCHW" else img_resolution[2]
        W = img_resolution[4] if data_format == "NDCHW" else img_resolution[3]
    else:
        raise Exception("No suitable dataformat!")

    # get the index of the cropped image based on the center position
    cropping_H_start = int((H - H_target) / 2)
    cropping_H_end = int(H / 2 + H_target / 2 - 1)
    cropping_W_start = int((W - W_target) / 2)
    cropping_W_end = int(W / 2 + W_target / 2 - 1)

    # get the output image
    output_image = None
    if pad_val is not None:
        # padding
        output_image = torch.ones_like(image) * pad_val if torch.is_tensor(image) else np.ones_like(image) * pad_val
        if data_format == "HWC":
            output_image[cropping_H_start:cropping_H_end + 1, cropping_W_start:cropping_W_end + 1, :] = \
                image[cropping_H_start:cropping_H_end + 1, cropping_W_start:cropping_W_end + 1, :]
        elif "CHW" in data_format:
            output_image[..., cropping_H_start:cropping_H_end + 1, cropping_W_start:cropping_W_end + 1] = \
                image[..., cropping_H_start:cropping_H_end + 1, cropping_W_start:cropping_W_end + 1]
    else:
        # no padding
        if data_format == "HWC":
            output_image = image[cropping_H_start:cropping_H_end + 1, cropping_W_start:cropping_W_end + 1, ...]
        elif "CHW" in data_format:
            output_image = image[..., cropping_H_start:cropping_H_end + 1, cropping_W_start:cropping_W_end + 1]

    return output_image


class Angular_Spectrum_Method:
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

        # 线性卷积需要填充0
        if linear_convolution:
            self.image_resolution = (slm_resolution[0] * 2, slm_resolution[1] * 2, self.num_color_num)
        else:
            self.image_resolution = (slm_resolution[0], slm_resolution[1], self.num_color_num)
        # 填充0之后设置图像的行数目和列数目
        self.num_rows = torch.as_tensor(self.image_resolution[0], device=self.gpu_id)
        self.num_columns = torch.as_tensor(self.image_resolution[1], device=self.gpu_id)

        # 波长
        self.wave_length = torch.as_tensor(wave_length, device=self.gpu_id, dtype=torch.float32).permute(2, 0,
                                                                                                         1)  # C*1*1
        self.wave_length = self.wave_length[None, None, ...]  # 1*1*C*1*1

        # 计算fx，fy，并变成坐标点坐标, 111HW(NDCHW)
        self.fx = torch.fft.fftfreq(self.num_rows, self.pixel_pitch).to(self.gpu_id)  # 高频在中间
        self.fy = torch.fft.fftfreq(self.num_columns, self.pixel_pitch).to(self.gpu_id)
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

        # # 构建汉宁窗函数
        # fx_hanning = 0.5 * (1 + torch.cos(torch.pi * self.fx / fx_max)) * (torch.abs(self.fx) < fx_max)
        # fy_hanning = 0.5 * (1 + torch.cos(torch.pi * self.fy / fy_max)) * (torch.abs(self.fy) < fy_max)
        #
        # # 结合汉宁窗和矩形窗得到最终的滤波器
        # H_filter = H_filter * fx_hanning * fy_hanning  # 1*1*C*H*W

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
        # 如果z是scalar，则python广播机制认定z: (1, 1, 1, 1, 1)NDCHW
        H = torch.exp(1j * 2 * torch.pi * z / self.wave_length *
                      torch.sqrt(1 - torch.square(self.fx * self.wave_length) - torch.square(
                          self.fy * self.wave_length))) * mask  # NDCHW

        return H

    def __call__(self, u, z, norm: str = "ortho", band_limited: bool = True):
        """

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

        # 系统函数
        z = torch.as_tensor(z, device=self.gpu_id)
        z = z.reshape([1, -1, 1, 1, 1])
        H = self.compute_H(z)  # NDCHW
        if band_limited:
            H_filter = self.compute_H_filter(z)
            H = H * H_filter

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

    def back_forth_prop(self, u, z, norm: str = "ortho", band_limited: bool = True):
        """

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
        z = torch.as_tensor(z, device=self.gpu_id)
        z = z.reshape([1, -1, 1, 1, 1])

        # 系统函数
        back_forth_depth = 0.3

        # forth H
        H_forth = self.compute_H(back_forth_depth)  # NDCHW
        if band_limited:
            H_forth_filter = self.compute_H_filter(back_forth_depth)
            H_forth = H_forth * H_forth_filter

        # back H
        H_back = self.compute_H(-back_forth_depth + z)  # NDCHW
        if band_limited:
            H_back_filter = self.compute_H_filter(-back_forth_depth + z)
            H_back = H_back * H_back_filter

        # combine H
        H = H_forth * H_back

        # 输出
        self.output_field = torch.fft.ifft2(self.U * H, dim=(-2, -1), norm=norm)  # NDCHW
        if self.linear_convolution:
            self.output_field = crop(image=self.output_field,
                                     data_format="ndchw",
                                     roi_shape=self.slm_resolution,
                                     pad_val=None)

        return self.output_field  # NDCHW


def srgb_gamma2lin(im_in):
    """converts from sRGB to linear color space"""
    thresh = 0.04045
    if torch.is_tensor(im_in):
        im_out = torch.where(im_in <= thresh, im_in / 12.92, ((im_in + 0.055) / 1.055) ** 2.4)
    else:
        im_out = np.where(im_in <= thresh, im_in / 12.92, ((im_in + 0.055) / 1.055) ** 2.4)
    return im_out


def srgb_lin2gamma(im_in):
    """converts from linear to sRGB color space"""
    thresh = 0.0031308
    if torch.is_tensor(im_in):
        im_out = torch.where(im_in <= thresh, 12.92 * im_in, 1.055 * (im_in ** (1 / 2.4)) - 0.055)
    else:
        im_out = np.where(im_in <= thresh, 12.92 * im_in, 1.055 * (im_in ** (1 / 2.4)) - 0.055)
    return im_out


def normalize_rgb_exr(im):
    im = np.power(abs(np.asarray(im)), 1 / 2.2)  # b-g-r
    im_max = np.amax(im)
    im_min = 0
    im = (im - im_min) / (im_max - im_min)  # normalize
    return im, im_max, im_min


def rescale_rgb_exr(im, im_max, im_min):
    im = np.power(abs(np.asarray(im)), 1 / 2.2)  # b-g-r
    im = (im - im_min) / (im_max - im_min)
    return im


def double_phase_coding(u):
    """
    cheeseboard method coding for converting a complex hologram to a phase-only hologram
    @param u: NCHW
    @return: -pi~pi NCHW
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

    return torch.exp(1j * phase)  # NCHW


def double_phase_constrain(shifted_phase, phase_offset):
    phase_zero_mean = shifted_phase - torch.mean(shifted_phase, dim=(2, 3), keepdim=True)
    phase_low = phase_zero_mean - phase_offset
    phase_high = phase_zero_mean + phase_offset
    phase = torch.zeros_like(shifted_phase)
    phase[..., 0::2, 0::2] = phase_low[..., 0::2, 0::2]
    phase[..., 0::2, 1::2] = phase_high[..., 0::2, 1::2]
    phase[..., 1::2, 0::2] = phase_high[..., 1::2, 0::2]
    phase[..., 1::2, 1::2] = phase_low[..., 1::2, 1::2]
    return phase


def log_l2(predictions, labels, criterion):
    def log10(x):
        x = torch.as_tensor(x)
        numerator = torch.log(x)
        denominator = torch.log(torch.tensor(10.0, dtype=numerator.dtype))
        return numerator / denominator

    def calImageGradients(images):
        # x is a 4-D tensor NCHW
        dx = images[..., :, 1:] - images[..., :, :-1]
        dy = images[..., 1:, :] - images[..., :-1, :]
        return dx, dy

    mse_intensity = criterion(labels, predictions)
    psnr_intensity = 20 * log10(1) - 10 * log10(mse_intensity)

    labels_dx, labels_dy = calImageGradients(labels)
    preds_dx, preds_dy = calImageGradients(predictions)
    mse_grad_x, mse_grad_y = criterion(labels_dx, preds_dx), \
        criterion(labels_dy, preds_dy)
    # psnr_grad_x, psnr_grad_y = -20 * log10(1) + 10 * log10(mse_grad_x), \
    #                            -20 * log10(1) + 10 * log10(mse_grad_y)
    loss = mse_intensity + 0.5 * (mse_grad_x + mse_grad_y)

    return loss, psnr_intensity


device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
m, cm, mm, um, nm = 1, 1e-2, 1e-3, 1e-6, 1e-9

data_dir = "../data/robot"
scene_name = "robot"
rgb_path = os.path.join(data_dir, "frame_0001_rgb.exr")
rgb = cv2.cvtColor(cv2.imread(rgb_path, -1), cv2.COLOR_BGR2RGB)
rgb, im_max, im_min = normalize_rgb_exr(rgb)
rgb = torch.from_numpy(rgb)[..., None].permute(3, 2, 0, 1).to(device)  #NCHW
resolution = (1024, 1024)
focal_target = []
N = 8
num_frame = 1   # time multiplexing
fs_index = np.linspace(start=0, stop=39, num=N, dtype=np.uint8)
depth = np.linspace(start=3*mm + 20*cm, stop=-3*mm + 20*cm, num=N, dtype=np.float32)
color = "rgb".lower()
num_channels = 1 if color in ["r", "g", "b"] else 3
color_index = {"r":0, "g":1, "b":2, "rgb": (0, 1, 2)}[color]
enable_wandb = False
# num_iterations = 500
num_iterations = 2000   # for frame 1
# scheduler_stone = 500
scheduler_stone = 2000  # for frame 1
hologram_dir = f"./results/holograms/FocalSGD"
rec_dir = f"./results/rec_images/FocalSGD/{scene_name}"
if not os.path.exists(hologram_dir):
    os.makedirs(hologram_dir)
if not os.path.exists(rec_dir):
    os.makedirs(rec_dir)

for i in fs_index:
    focal_i = cv2.cvtColor(cv2.imread(data_dir+f"/frame_0001_focal{i:02d}_accum.exr", -1), cv2.COLOR_BGR2RGB)
    focal_i = rescale_rgb_exr(focal_i, im_max, im_min)
    focal_i = torch.from_numpy(focal_i)[..., None].permute(3, 2, 0, 1).to(device)
    if color_index in [0, 1, 2]:
        focal_target.append(focal_i[:, color_index, None, ...])  # N1HW
    else:
        focal_target.append(focal_i[:, color_index, ...])  # N3HW

# 随机初始化相位参数
initial_phase = torch.rand((1, num_channels*num_frame, resolution[0], resolution[1]), device=device, dtype=torch.float32) - 0.5  # NCHW
phase = initial_phase  # NCHW, -0.5~0.5
phase.requires_grad = True  # updatable
# lr = 1
lr = 1e-1  # for frame 1
lr_s = 5e-3
parameters = [{'params': phase, 'lr': lr}]
s = torch.tensor(1., requires_grad=False, device=device)    # +s(True), lr_s, cropping image
parameters = parameters + [{'params': s, 'lr': lr_s}]

# 优化设置
loss_function = torch.nn.MSELoss().to(device)
optim = torch.optim.Adam(parameters, lr=lr)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optim, milestones=[scheduler_stone], gamma=0.2)

WAVE_LENGTH_COLOR_R, WAVE_LENGTH_COLOR_G, WAVE_LENGTH_COLOR_B = 638 * nm, 520 * nm, 450 * nm
PIXEL_PITCH = 6.4 * um
pixel_pitch = PIXEL_PITCH  # pixel pitch
wavelength = np.array([[[WAVE_LENGTH_COLOR_R,
                         WAVE_LENGTH_COLOR_G,
                         WAVE_LENGTH_COLOR_B]]])
if color in ["r", "g", "b"]:
    wavelength = wavelength[..., color_index, None]
else:
    wavelength = wavelength[..., color_index]

pixel_pitch = PIXEL_PITCH  # pixel pitch
propagator = Angular_Spectrum_Method(wave_length=wavelength,
                                     slm_resolution=resolution,  #  (row, column)
                                     pixel_pitch=pixel_pitch,
                                     gpu_id=device,
                                     linear_convolution=True)

if enable_wandb:
    # start a new wandb run to track this script
    wandb.init(
        # set the wandb project where this run will be logged
        project="deepfocus",

        # track hyperparameters and run metadata
        config={
            "None": None,
        }
    )

if enable_wandb:
    wandb.log({"GT0": wandb.Image(
        (focal_target[0][0, ...].permute(1, 2, 0).detach().to("cpu").numpy() * 255).astype(np.int32))}, step=i)
    wandb.log({"GT1": wandb.Image(
        (focal_target[N // 2][0, ...].permute(1, 2, 0).detach().to("cpu").numpy() * 255).astype(np.int32))}, step=i)
    wandb.log({"GT2": wandb.Image(
        (focal_target[N - 1][0, ...].permute(1, 2, 0).detach().to("cpu").numpy() * 255).astype(np.int32))}, step=i)

# 优化相位
t_iteration = tqdm.tqdm(range(num_iterations))
for i in t_iteration: # iteration
    # 梯度清空
    optim.zero_grad()

    rec_int_list = []
    loss = 0
    psnr, ssim = [], []
    for j in range(N):  # depth
        rec_int_frame_list = []
        for k in range(num_frame):  # frame
            # 前向仿真
            u_slm = torch.exp(1j * phase[:, k*num_channels:(k+1)*num_channels, ...])  # NCHW
            rec_field = propagator(u_slm, z=depth[j], band_limited=True)[:, 0, ...]  # N1CHW -> NCHW
            # rec_int_frame = srgb_lin2gamma((torch.abs(rec_field)) ** 2)
            rec_int_frame = torch.abs(rec_field)
            rec_int_frame_list.append(rec_int_frame)
        rec_int = torch.mean(torch.stack(rec_int_frame_list, dim=0), dim=0)
        rec_int_list.append(rec_int)    # NCHW

        # 计算损失函数
        loss_local, psnr_local = log_l2(s * rec_int, focal_target[j], loss_function)
        loss += loss_local
        # loss_local = loss_function(s * reconstruction_intensity, focal_target[j])
        psnr_i = psnr_tensor(focal_target[j], s*rec_int)
        ssim_i = ssim_tensor(focal_target[j], s*rec_int)
        psnr.append(psnr_i.item())
        ssim.append(ssim_i.item())


    loss /= N
    if i % 50 == 0:
        # wandb
        if enable_wandb:
            wandb.log({'loss': loss.item()}, step=i)
            wandb.log({'psnr': np.mean(psnr)}, step=i)
            wandb.log({"rec0": wandb.Image(
                (rec_int_list[0][0, ...].permute(1, 2, 0).detach().to("cpu").numpy() * 255).astype(
                    np.int32))}, step=i)
            wandb.log({"rec1": wandb.Image(
                (rec_int_list[N // 2][0, ...].permute(1, 2, 0).detach().to("cpu").numpy() * 255).astype(
                    np.int32))}, step=i)
            wandb.log({"rec2": wandb.Image(
                (rec_int_list[N - 1][0, ...].permute(1, 2, 0).detach().to("cpu").numpy() * 255).astype(
                    np.int32))}, step=i)

        # wandb.log({"phs": wandb.Image(
        #     ((phase % (2 * torch.pi) / 2 / torch.pi)[0, ...].permute(1, 2, 0).detach().to("cpu").numpy() * 255).astype(
        #         np.int32))}, step=i)
        # cv2.imwrite("tmp0.png",
        #             (rec_int_list[0][0, ...].permute(1, 2, 0).detach().to("cpu").numpy() * 255).astype(
        #                 np.int32))
        # cv2.imwrite("tmp1.png",
        #             (rec_int_list[N // 2][0, ...].permute(1, 2, 0).detach().to("cpu").numpy() * 255).astype(
        #                 np.int32))
        # cv2.imwrite("tmp2.png",
        #             (rec_int_list[N - 1][0, ...].permute(1, 2, 0).detach().to("cpu").numpy() * 255).astype(
        #                 np.int32))
        # for k in range(num_frame):
        #     phase_frame_i = toSave((phase[:, k*num_channels:(k+1)*num_channels, ...] % (2 * torch.pi) / 2 / torch.pi)[0, ...].permute(1, 2, 0).detach())
        #     phase_frame_i = cv2.cvtColor(phase_frame_i, cv2.COLOR_RGB2BGR)
        #     cv2.imwrite(hologram_dir+f"/phase_{k}.png", phase_frame_i)

    loss.backward()
    optim.step()
    scheduler.step()

    # t_iteration.set_postfix(lr=scheduler.get_last_lr())
    t_iteration.set_postfix(loss=loss.item(), psnr=np.mean(psnr), ssim=np.mean(ssim))


if enable_wandb:
    wandb.finish()

focal_video = []
for i in range(len(rec_int_list)): # NCHW
    rec_i = rec_int_list[i]
    psnr_i, ssim_i = psnr[i], ssim[i]
    rec_i = toSave(rec_i[0, ...].permute(1, 2, 0).detach()) # HWC 0-255, uint8
    focal_video.append(rec_i)
    cv2.imwrite(rec_dir+f"/{i}_({psnr_i:.3f}_{ssim_i:.3f}).png", rec_i[..., ::-1])

imageio.mimsave(os.path.join(rec_dir, f"({np.mean(psnr):.3f}_{np.mean(ssim):.3f}).mp4"), focal_video, fps=8)  # rec focal stack video (scene_(psnr, ssim).mp4)
for i in range(num_frame):
    hologram_frame_i = toSave((phase % (2 * torch.pi) / (2 * torch.pi))[0, i*num_channels:(i+1)*num_channels, ...].permute(1, 2, 0))[..., ::-1]
    Flag = cv2.imwrite(os.path.join(hologram_dir, f"{scene_name}_{i}_({np.mean(psnr):.3f}_{np.mean(ssim):.3f}).png"), hologram_frame_i)
    print(f"Writing frame {i} {Flag}.\n")
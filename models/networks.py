import time
from typing import Callable



import torchvision.transforms.v2
from torch import Tensor
from torch.backends import cudnn
from holo2lf import lf2holo, holo2lf
from util import Angular_Spectrum_Method, norm
'''A number of custom pytorch modules with sane defaults that I find useful for model prototyping.'''
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torchvision.ops import SqueezeExcitation as SqEx
import numpy as np
import torch.nn.functional as F
from torch.nn import init

# From https://gist.github.com/wassname/ecd2dac6fc8f9918149853d17e3abf02
class Conv2dSame(torch.nn.Module):
    '''2D convolution that pads to keep spatial dimensions equal.
    Cannot deal with stride. Only quadratic kernels (=scalar kernel_size).
    '''

    def __init__(self, in_channels, out_channels, kernel_size, bias=True, padding_layer=nn.ReflectionPad2d):
        '''
        :param in_channels: Number of input channels
        :param out_channels: Number of output channels
        :param kernel_size: Scalar. Spatial dimensions of kernel (only quadratic kernels supported).
        :param bias: Whether or not to use bias.
        :param padding_layer: Which padding to use. Default is reflection padding.
        '''
        super().__init__()
        ka = kernel_size // 2
        kb = ka - 1 if kernel_size % 2 == 0 else ka
        self.net = nn.Sequential(
            padding_layer((ka, kb, ka, kb)),
            nn.Conv2d(in_channels, out_channels, kernel_size, bias=bias, stride=1)
        )

        self.weight = self.net[1].weight
        self.bias = self.net[1].bias

    def forward(self, x):
        return self.net(x)

class UpBlock(nn.Module):
    '''A 2d-conv upsampling block with a variety of options for upsampling, and following best practices / with
    reasonable defaults. (LeakyReLU, kernel size multiple of stride)
    '''

    def __init__(self,
                 in_channels,
                 out_channels,
                 post_conv=True,
                 use_dropout=False,
                 dropout_prob=0.1,
                 norm=nn.BatchNorm2d,
                 upsampling_mode='transpose'):
        '''
        :param in_channels: Number of input channels
        :param out_channels: Number of output channels
        :param post_conv: Whether to have another convolutional layer after the upsampling layer.
        :param use_dropout: bool. Whether to use dropout or not.
        :param dropout_prob: Float. The dropout probability (if use_dropout is True)
        :param norm: Which norm to use. If None, no norm is used. Default is Batchnorm with affinity.
        :param upsampling_mode: Which upsampling mode:
                transpose: Upsampling with stride-2, kernel size 4 transpose convolutions.
                bilinear: Feature map is upsampled with bilinear upsampling, then a conv layer.
                nearest: Feature map is upsampled with nearest neighbor upsampling, then a conv layer.
                shuffle: Feature map is upsampled with pixel shuffling, then a conv layer.
        '''
        super().__init__()

        net = list()

        if upsampling_mode == 'transpose':
            net += [nn.ConvTranspose2d(in_channels,
                                       out_channels,
                                       kernel_size=4,
                                       stride=2,
                                       padding=1,
                                       bias=True if norm is None else False)]
        elif upsampling_mode == 'bilinear':
            net += [nn.UpsamplingBilinear2d(scale_factor=2)]
            net += [
                Conv2dSame(in_channels, out_channels, kernel_size=3, bias=True if norm is None else False)]
        elif upsampling_mode == 'nearest':
            net += [nn.UpsamplingNearest2d(scale_factor=2)]
            net += [
                Conv2dSame(in_channels, out_channels, kernel_size=3, bias=True if norm is None else False)]
        elif upsampling_mode == 'shuffle':
            # net += [nn.PixelShuffle(upscale_factor=2)]
            # net += [
            #     Conv2dSame(in_channels // 4, out_channels, kernel_size=3,
            #                bias=True if norm is None else False)]

            net += [Conv2dSame(in_channels, out_channels*4, kernel_size=3,
                           bias=True if norm is None else False)]
            net += [nn.PixelShuffle(upscale_factor=2)]
        else:
            raise ValueError("Unknown upsampling mode!")

        if norm is not None:
            net += [norm(out_channels, affine=True)]

        net += [nn.ReLU(True)]

        if use_dropout:
            net += [nn.Dropout2d(dropout_prob, False)]

        if post_conv:
            net += [Conv2dSame(out_channels,
                               out_channels,
                               kernel_size=3,
                               bias=True if norm is None else False)]

            if norm is not None:
                net += [norm(out_channels, affine=True)]

            net += [nn.ReLU(True)]

            if use_dropout:
                net += [nn.Dropout2d(0.1, False)]

        self.net = nn.Sequential(*net)

    def forward(self, x, skipped=None):
        if skipped is not None:
            input = torch.cat([skipped, x], dim=1)
        else:
            input = x
        return self.net(input)

class DownBlock(nn.Module):
    '''A 2D-conv downsampling block following best practices / with reasonable defaults
    (LeakyReLU, kernel size multiple of stride)
    '''

    def __init__(self,
                 in_channels,
                 out_channels,
                 prep_conv=True,
                 middle_channels=None,
                 use_dropout=False,
                 dropout_prob=0.1,
                 norm=nn.BatchNorm2d):
        '''
        :param in_channels: Number of input channels
        :param out_channels: Number of output channels
        :param prep_conv: Whether to have another convolutional layer before the downsampling layer.
        :param middle_channels: If prep_conv is true, this sets the number of channels between the prep and downsampling
                                convs.
        :param use_dropout: bool. Whether to use dropout or not.
        :param dropout_prob: Float. The dropout probability (if use_dropout is True)
        :param norm: Which norm to use. If None, no norm is used. Default is Batchnorm with affinity.
        '''
        super().__init__()

        if middle_channels is None:
            middle_channels = in_channels

        net = list()

        if prep_conv:
            net += [nn.ReflectionPad2d(1),
                    nn.Conv2d(in_channels,
                              middle_channels,
                              kernel_size=3,
                              padding=0,
                              stride=1,
                              bias=True if norm is None else False)]

            if norm is not None:
                net += [norm(middle_channels, affine=True)]

            net += [nn.LeakyReLU(0.2, True)]

            if use_dropout:
                net += [nn.Dropout2d(dropout_prob, False)]

        net += [nn.ReflectionPad2d(1),
                nn.Conv2d(middle_channels,
                          out_channels,
                          kernel_size=4,
                          padding=0,
                          stride=2,
                          bias=True if norm is None else False)]

        if norm is not None:
            net += [norm(out_channels, affine=True)]

        net += [nn.LeakyReLU(0.2, True)]

        if use_dropout:
            net += [nn.Dropout2d(dropout_prob, False)]

        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x)

class UnetSkipConnectionBlock(nn.Module):
    '''Helper class for building a 2D unet.
    '''

    def __init__(self,
                 outer_nc,
                 inner_nc,
                 upsampling_mode,
                 norm=nn.BatchNorm2d,
                 submodule=None,
                 use_dropout=False,
                 dropout_prob=0.1):
        super().__init__()

        if submodule is None:
            model = [DownBlock(outer_nc, inner_nc, use_dropout=use_dropout, dropout_prob=dropout_prob, norm=norm),
                     UpBlock(inner_nc, outer_nc, use_dropout=use_dropout, dropout_prob=dropout_prob, norm=norm,
                             upsampling_mode=upsampling_mode)]
        else:
            model = [DownBlock(outer_nc, inner_nc, use_dropout=use_dropout, dropout_prob=dropout_prob, norm=norm),
                     submodule,
                     UpBlock(2 * inner_nc, outer_nc, use_dropout=use_dropout, dropout_prob=dropout_prob, norm=norm,
                             upsampling_mode=upsampling_mode)]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        forward_passed = self.model(x)
        return torch.cat([x, forward_passed], 1)

class Unet(nn.Module):
    '''A 2d-Unet implementation with sane defaults.
    '''

    def __init__(self,
                 in_channels,
                 out_channels,
                 nf0,
                 num_down,
                 max_channels,
                 use_dropout,
                 upsampling_mode='transpose',
                 dropout_prob=0.1,
                 norm=nn.BatchNorm2d,
                 outermost_linear=False):
        '''
        :param in_channels: Number of input channels
        :param out_channels: Number of output channels
        :param nf0: Number of features at highest level of U-Net
        :param num_down: Number of downsampling stages.
        :param max_channels: Maximum number of channels (channels multiply by 2 with every downsampling stage)
        :param use_dropout: Whether to use dropout or no.
        :param dropout_prob: Dropout probability if use_dropout=True.
        :param upsampling_mode: Which type of upsampling should be used. See "UpBlock" for documentation.
        :param norm: Which norm to use. If None, no norm is used. Default is Batchnorm with affinity.
        :param outermost_linear: Whether the output layer should be a linear layer or a nonlinear one.
        '''
        super().__init__()

        assert (num_down > 0), "Need at least one downsampling layer in UNet."

        # Define the in block
        self.in_layer = [Conv2dSame(in_channels, nf0, kernel_size=3, bias=True if norm is None else False)]
        if norm is not None:
            self.in_layer += [norm(nf0, affine=True)]
        self.in_layer += [nn.LeakyReLU(0.2, True)]

        if use_dropout:
            self.in_layer += [nn.Dropout2d(dropout_prob)]
        self.in_layer = nn.Sequential(*self.in_layer)

        # Define the center UNet block
        self.unet_block = UnetSkipConnectionBlock(min(2 ** (num_down - 1) * nf0, max_channels),
                                                  min(2 ** (num_down - 1) * nf0, max_channels),
                                                  use_dropout=use_dropout,
                                                  dropout_prob=dropout_prob,
                                                  norm=None,  # Innermost has no norm (spatial dimension 1)
                                                  upsampling_mode=upsampling_mode)

        for i in list(range(0, num_down - 1))[::-1]:
            self.unet_block = UnetSkipConnectionBlock(min(2 ** i * nf0, max_channels),
                                                      min(2 ** (i + 1) * nf0, max_channels),
                                                      use_dropout=use_dropout,
                                                      dropout_prob=dropout_prob,
                                                      submodule=self.unet_block,
                                                      norm=norm,
                                                      upsampling_mode=upsampling_mode)

        # Define the out layer. Each unet block concatenates its inputs with its outputs - so the output layer
        # automatically receives the output of the in_layer and the output of the last unet layer.
        self.out_layer = [Conv2dSame(2 * nf0,
                                     out_channels * 3,
                                     kernel_size=5,
                                     bias=outermost_linear or (norm is None)),
                          Conv2dSame(out_channels * 3,
                                     out_channels * 2,
                                     kernel_size=3,
                                     bias=outermost_linear or (norm is None)),
                          Conv2dSame(out_channels * 2,
                                     out_channels,
                                     kernel_size=1,
                                     bias=outermost_linear or (norm is None))]

        if not outermost_linear:
            if norm is not None:
                self.out_layer += [norm(out_channels, affine=True)]
            self.out_layer += [nn.ReLU(True)]

            if use_dropout:
                self.out_layer += [nn.Dropout2d(dropout_prob)]
        self.out_layer = nn.Sequential(*self.out_layer)

        self.out_layer_weight = self.out_layer[0].weight

    def forward(self, x):
        in_layer = self.in_layer(x)
        unet = self.unet_block(in_layer)
        out_layer = self.out_layer(unet)
        return out_layer

class InitialPhaseUnet(nn.Module):
    """computes the initial input phase given a target amplitude"""

    def __init__(self, in_channels, out_channels, num_down=4, num_features_init=16, max_features=256,
                 norm=nn.BatchNorm2d):
        super(InitialPhaseUnet, self).__init__()

        # net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
        #             use_dropout=False,
        #             upsampling_mode='transpose',
        #             norm=norm,
        #             outermost_linear=True),
        #        nn.Hardtanh(-math.pi, math.pi)]
        net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
                    use_dropout=False,
                    upsampling_mode='transpose',
                    norm=norm,
                    outermost_linear=True)]

        self.net = nn.Sequential(*net)

    def forward(self, amp):
        out_phase = self.net(amp)
        # out_phase = torch.atan2(out_phase[:, 1:, :, :], out_phase[:, :1, :, :])
        return out_phase

class InitialPhaseUnet_lf(nn.Module):
    """computes the initial input phase given a target amplitude"""

    def __init__(self, in_channels, out_channels, num_down=4, num_features_init=16, max_features=256,
                 norm=nn.BatchNorm2d):
        super(InitialPhaseUnet_lf, self).__init__()

        net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
                    use_dropout=False,
                    upsampling_mode='transpose',
                    norm=norm,
                    outermost_linear=True)]
        # net = [SwinUNet(img_size=1024,
        #         patch_size=4,
        #         in_chans=in_channels,
        #         out_chans=out_channels,
        #         embed_dim=128,
        #         depths=[2, 2, 2, 2],
        #         num_heads=[4, 8, 16, 32],
        #         window_size=16,
        #         mlp_ratio=4.,
        #         drop_rate=0.0,
        #         attn_drop_rate=0.0,
        #         drop_path_rate=0.0)]

        self.net = nn.Sequential(*net)

    def forward(self, amp):
        out_phase = self.net(amp)
        # out_phase = torch.atan2(out_phase[:, 1:, :, :], out_phase[:, :1, :, :])
        return out_phase

class FinalPhaseOnlyUnet(nn.Module):
    """computes the final SLM phase given a naive SLM amplitude and phase"""

    def __init__(self, in_channels=6, out_channels=3, num_down=4, num_features_init=16, max_features=256,
                 norm=nn.BatchNorm2d, ):
        super(FinalPhaseOnlyUnet, self).__init__()

        # net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
        #             use_dropout=False,
        #             upsampling_mode='transpose',
        #             norm=norm,
        #             outermost_linear=True),
        #        nn.Hardtanh(-math.pi, math.pi)]

        net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
                    use_dropout=False,
                    upsampling_mode='transpose',
                    norm=norm,
                    outermost_linear=True), ]

        self.net = nn.Sequential(*net)

    def forward(self, amp_phase):
        out_phase = self.net(amp_phase)
        # out_phase = torch.atan2(out_phase[:, 1:, :, :], out_phase[:, :1, :, :])
        return out_phase

class FinalPhaseOnlyUnet_lf(nn.Module):
    """computes the final SLM phase given a naive SLM amplitude and phase"""

    def __init__(self, in_channels=6, out_channels=3, num_down=4, num_features_init=16, max_features=256,
                 norm=nn.BatchNorm2d, ):
        super(FinalPhaseOnlyUnet_lf, self).__init__()

        # net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
        #             use_dropout=False,
        #             upsampling_mode='transpose',
        #             norm=norm,
        #             outermost_linear=True),
        #        nn.Hardtanh(-math.pi, math.pi)]

        net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
                    use_dropout=False,
                    upsampling_mode='transpose',
                    norm=norm,
                    outermost_linear=True), ]
        # net = [SwinUNet(img_size=1024,
        #         patch_size=4,
        #         in_chans=in_channels,
        #         out_chans=out_channels,
        #         embed_dim=128,
        #         depths=[2, 2, 2, 2],
        #         num_heads=[4, 8, 16, 32],
        #         window_size=16,
        #         mlp_ratio=4.,
        #         drop_rate=0.0,
        #         attn_drop_rate=0.0,
        #         drop_path_rate=0.0)]

        self.net = nn.Sequential(*net)

    def forward(self, amp_phase):
        out_cpx = self.net(amp_phase)
        return out_cpx

class ErrorCompUnet(nn.Module):
    """computes the final SLM phase given a naive SLM amplitude and phase"""

    def __init__(self, in_channels=6, out_channels=6, num_down=4, num_features_init=16, max_features=256,
                 norm=nn.BatchNorm2d, ):
        super(ErrorCompUnet, self).__init__()

        # net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
        #             use_dropout=False,
        #             upsampling_mode='transpose',
        #             norm=norm,
        #             outermost_linear=True),
        #        nn.Hardtanh(-math.pi, math.pi)]

        net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
                    use_dropout=False,
                    upsampling_mode='transpose',
                    norm=norm,
                    outermost_linear=True), ]

        self.net = nn.Sequential(*net)

    def forward(self, amp_phase):
        # out_phase = torch.atan2(out_phase[:, 1:, :, :], out_phase[:, :1, :, :])
        return self.net(amp_phase)


""" Parts of the U-Net model """

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super(DoubleConv, self).__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding="same", bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.LeakyReLU(0.2, inplace=True),    # origin
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding="same", bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),    # origin
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            # nn.MaxPool2d((2, 2), (2, 2), return_indices=False),    # origin
            nn.AvgPool2d(2),
            DoubleConv(in_channels, out_channels)
        )


    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                    nn.Conv2d(in_channels // 2, in_channels // 2, kernel_size=3, padding="same",
                                              bias=True))
            self.conv = DoubleConv(in_channels, out_channels)

        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=4, stride=2, padding=2)
            self.conv = DoubleConv(in_channels, out_channels)

            # self.up = EUCB(in_channels//2, in_channels//2)
            # self.conv = DoubleConv(in_channels, out_channels)

            # self.up = DySample(in_channels//2)
            # self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        # self.conv = DoubleConv(in_channels, out_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding="same", bias=True)

    def forward(self, x):
        return self.conv(x)


""" Full assembly of the parts to form the complete network """


class YNet(nn.Module):
    def __init__(self, in_channels0, in_channels1, out_channels, num_down, initial_channel=32, bilinear=False):
        super(YNet, self).__init__()
        self.in_channels0 = in_channels0
        self.in_channels1 = in_channels1
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.num_down = num_down
        # self.init_channel = initial_channel
        self.init_channel0 = initial_channel
        self.init_channel1 = initial_channel

        # branch 0
        self.inc0 = (DoubleConv(in_channels0, self.init_channel0))
        self.down_branch0 = nn.ModuleList()
        out_channels_branch0 = self.init_channel0
        for i in range(num_down):
            in_channels_branch0 = out_channels_branch0
            out_channels_branch0 = in_channels_branch0 * 2
            self.down_branch0.append(Down(in_channels_branch0, out_channels_branch0))

        # branch 1
        self.inc1 = (DoubleConv(in_channels1, self.init_channel1))
        self.down_branch1 = nn.ModuleList()
        out_channels_branch1 = self.init_channel1
        for i in range(num_down):
            in_channels_branch1 = out_channels_branch1
            out_channels_branch1 = in_channels_branch1 * 2
            self.down_branch1.append(Down(in_channels_branch1, out_channels_branch1))

        # shared bottleneck
        self.bottleneck = (DoubleConv(out_channels_branch1 + out_channels_branch0,
                                      (out_channels_branch1 + out_channels_branch0) // 2))

        # up
        self.up = nn.ModuleList()
        out_channels_up = (out_channels_branch1 + out_channels_branch0) // 2
        for i in range(num_down):
            in_channels_up = out_channels_up * 2
            out_channels_up = (self.init_channel0 + self.init_channel1) // 2 if i == num_down - 1 else in_channels_up // (
                    2 * 2)

            self.up.append(Up(in_channels_up, out_channels_up, bilinear=bilinear))

        self.outc = (OutConv((self.init_channel0 + self.init_channel1) // 2, out_channels))

    def forward(self, x0, x1):
        # down branch 0
        x_branch0 = []
        x_branch0.append(self.inc0(x0))
        for i in range(self.num_down):
            x_branch0.append(self.down_branch0[i](x_branch0[i]))

        # down branch 1
        x_branch1 = []
        x_branch1.append(self.inc1(x1))
        for i in range(self.num_down):
            x_branch1.append(self.down_branch1[i](x_branch1[i]))

        # shared down branch
        x_bottleneck = self.bottleneck(torch.concat([x_branch0[-1], x_branch1[-1]], dim=1))

        # up
        x = 0
        for i in range(self.num_down):
            if i == 0:
                x = self.up[i](x_bottleneck, torch.concat([x_branch0[-1 * i - 2], x_branch1[-1 * i - 2]], dim=1))
            else:
                x = self.up[i](x, torch.concat([x_branch0[-1 * i - 2], x_branch1[-1 * i - 2]], dim=1))
        out = self.outc(x)
        return out

class InitialPhaseYnet(nn.Module):
    """computes the final SLM phase given a naive SLM amplitude and phase"""

    def __init__(self, in_channels0=3, in_channels1=7, out_channels=3, num_down=3, initial_channel=32, bilinear=False):
        super(InitialPhaseYnet, self).__init__()

        # net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
        #             use_dropout=False,
        #             upsampling_mode='transpose',
        #             norm=norm,
        #             outermost_linear=True),
        #        nn.Hardtanh(-math.pi, math.pi)]

        self.net = YNet(in_channels0=in_channels0, in_channels1=in_channels1, out_channels=out_channels,
                        num_down=num_down, initial_channel=initial_channel, bilinear=bilinear)

        # self.net = nn.Sequential(*net)

    def forward(self, x, y):
        out_phase = self.net(x, y)
        # out_phase = nn.Sigmoid()(out_phase)*torch.pi
        # out_phase = torch.atan2(out_phase[:, 1:, :, :], out_phase[:, :1, :, :])
        return out_phase

class FinalPhaseOnlyYnet(nn.Module):
    """computes the final SLM phase given a naive SLM amplitude and phase"""

    def __init__(self, in_channels0=3, in_channels1=3, out_channels=3, num_down=3, initial_channel=32, bilinear=False):
        super(FinalPhaseOnlyYnet, self).__init__()

        # net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
        #             use_dropout=False,
        #             upsampling_mode='transpose',
        #             norm=norm,
        #             outermost_linear=True),
        #        nn.Hardtanh(-math.pi, math.pi)]

        self.net = YNet(in_channels0=in_channels0, in_channels1=in_channels1, out_channels=out_channels,
                        num_down=num_down, initial_channel=initial_channel, bilinear=bilinear)
        # self.net = nn.Sequential(*net)

    def forward(self, x, y):
        out_phase = self.net(x, y)
        # out_phase = nn.Sigmoid()(out_phase)*torch.pi
        # out_phase = torch.atan2(out_phase[:, 1:, :, :], out_phase[:, :1, :, :])
        return out_phase

class ErrorCompYnet(nn.Module):
    """computes the final SLM phase given a naive SLM amplitude and phase"""

    def __init__(self, in_channels0=3, in_channels1=7, out_channels=6, num_down=3, initial_channel=16, bilinear=False):
        super(ErrorCompYnet, self).__init__()

        # net = [Unet(in_channels, out_channels, num_features_init, num_down, max_features,
        #             use_dropout=False,
        #             upsampling_mode='transpose',
        #             norm=norm,
        #             outermost_linear=True),
        #        nn.Hardtanh(-math.pi, math.pi)]

        self.net = YNet(in_channels0=in_channels0, in_channels1=in_channels1, out_channels=out_channels,
                        num_down=num_down, initial_channel=initial_channel, bilinear=bilinear)

        # self.net = nn.Sequential(*net)

    def forward(self, x, y):
        out_amp_phase = self.net(x, y)
        # out_amp_phase[:, :3, ...] = nn.Sigmoid()(out_amp_phase[:, :3, ...])
        # out_amp_phase[:, 3:6, ...] = nn.Hardtanh(-torch.pi, torch.pi)(out_amp_phase[:, 3:6, ...])
        # out_phase = torch.atan2(out_amp_phase[:, 2:3, :, :], out_amp_phase[:, 1:2, :, :])
        # outamp_phase = torch.concat([out_amp_phase[:, :1, :, :], out_phase], dim=1)
        return out_amp_phase
        # return torch.concat([nn.Sigmoid()(out_amp_phase[:, :3, ...]),
        #                      nn.Hardtanh(-torch.pi, torch.pi)(out_amp_phase[:, 3:6, ...])], dim=1)

def double_phase_coding(slm_amp_phase):
    """
    cheeseboard method coding for converting a complex hologram to a phase-only hologram
    @param u: NCHW
    @return: -pi~pi NCHW
    """
    u = slm_amp_phase[:, :3, ...] * torch.exp(1j * slm_amp_phase[:, 3:6, ...])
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

    return phase % (2 * torch.pi)  # NCHW, 0~2pi

def Anti_aliasing_double_phase_coding(slm_amp_phase, kernel_size=(5, 5), sigma=1):
    u = slm_amp_phase[:, :3, ...] * torch.exp(1j * slm_amp_phase[:, 3:6, ...])
    # make sure that kernel size is odd
    for i in kernel_size:
        if i % 2 == 0:
            raise Exception("Kernel size should be odd!")

    m, n = [(i - 1) / 2 for i in kernel_size]
    x, y = np.ogrid[-m:m + 1, -n:n + 1]
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    gaussian_kernel = torch.exp(-1 * (x ** 2 + y ** 2) / (2 * sigma ** 2))
    gaussian_kernel[gaussian_kernel < torch.finfo(gaussian_kernel.dtype).eps * gaussian_kernel.max()] = 0
    summation = torch.sum(gaussian_kernel)
    if summation != 0:
        gaussian_kernel = gaussian_kernel / summation
    gaussian_kernel = gaussian_kernel[:, :, None, None].repeat(1, 1, 3, 1).permute(2, 3, 0,
                                                                                   1)  # output_channels input_channels/groups HW
    gaussian_kernel = gaussian_kernel.to(torch.float32)
    gaussian_kernel = gaussian_kernel.to(u.device)

    u_real = torch.real(u)  # NCHW
    u_real = F.conv2d(u_real, gaussian_kernel, stride=(1, 1), padding="same", groups=3)
    u_imag = torch.imag(u)
    u_imag = F.conv2d(u_imag, gaussian_kernel, stride=(1, 1), padding="same", groups=3)
    u_filtered = torch.complex(u_real, u_imag)

    phase = double_phase_coding(torch.concat([torch.abs(u_filtered), torch.angle(u_filtered)], dim=1))
    return phase

class DeepFocusModel(nn.Module):
    def __init__(self, input_dim, output_dim, interleave_rate=1, renormalize_input=True, renorm_scale=1.0,
                 weight_var_scale=0.25, bias_stddev=0.01):
        super(DeepFocusModel, self).__init__()
        self.L = 12
        self.fw_constant = 3
        self.fnum_constant = 128
        self.interleave_rate = interleave_rate
        self.output_dim = output_dim
        self.input_dim = input_dim
        self.renormalize_input = renormalize_input
        self.renorm_scale = renorm_scale

        self.fw = [self.fw_constant] * self.L
        self.fnum = [self.fnum_constant] * (self.L - 1) + [self.output_dim * (self.interleave_rate ** 2)]

        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for i in range(self.L):
            if i == 0:
                in_dim = self.input_dim * (self.interleave_rate ** 2)
            else:
                in_dim = self.fnum[i - 1]

            out_dim = self.fnum[i]

            conv = nn.Conv2d(in_dim, out_dim, kernel_size=self.fw[i], padding=self.fw[i] // 2)
            nn.init.xavier_uniform_(conv.weight, gain=weight_var_scale)
            nn.init.normal_(conv.bias, std=bias_stddev)

            self.layers.append(conv)
            self.batch_norms.append(nn.BatchNorm2d(out_dim))

    def forward(self, x):
        x = self.interleave(self.interleave_rate, x)

        if self.renormalize_input:
            x = (x - 0.5 * self.renorm_scale)

        prev_layers = [x] + [None] * (self.L - 1)

        for i in range(self.L):
            if i == 0:
                input_layer = x
            elif (i < 3) or (i % 2 == 0):
                input_layer = prev_layers[i - 1]
            else:
                input_layer = prev_layers[i - 1] + prev_layers[i - 3]

            if i == self.L - 1:
                out = self.layers[i](input_layer)
                # out = self.batch_norms[i](out)
                out = torch.tanh(out)
                pass
            else:
                out = self.layers[i](input_layer)
                out = self.batch_norms[i](out)
                out = F.elu(out)

            prev_layers[i] = out

        out = 0.5 + 0.5 * out
        out = self.deinterleave(self.interleave_rate, out)

        return out

    def deinterleave(self, rate, x):
        if rate == 1:
            return x
        else:
            return F.pixel_shuffle(x, rate)

    def interleave(self, rate, x):
        if rate == 1:
            return x
        else:
            return F.pixel_unshuffle(x, rate)

class Intensity(nn.Module):
    def __init__(self, c):
        super(Intensity, self).__init__()

        # Define the fully connected layers
        self.fc1 = nn.Linear(c, 8)  # Input: 3 scalars, Output: 64 neurons
        self.fc2 = nn.Linear(8, 8)  # Hidden: 64 neurons, Output: 64 neurons
        self.fc3 = nn.Linear(8, c)  # Hidden: 64 neurons, Output: 3 scalars (final output)

        # Define the activation function (ReLU) for hidden layers
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Pass through the network layers with ReLU activation
        x = self.relu(self.fc1(x))  # First hidden layer
        x = self.relu(self.fc2(x))  # Second hidden layer
        x = self.sigmoid(self.fc3(x)) * 2  # Second hidden layer
        return x

class RenderHolo(nn.Module):
    def __init__(self, propagator, depth, fs_index, net_name="UNet+FullColor", N_mid=19, color="rgb"):
        super(RenderHolo, self).__init__()
        self.propagator = propagator
        self.fs_index = fs_index
        self.N = len(fs_index)
        self.N_mid = N_mid
        self.distance = depth
        self.band_limited = True
        self.checkpoint = False
        self.color = color
        self.C = 1 if self.color.upper() in ["R", "G", "B"] else 3
        self.net_name = net_name.lower()
        if self.net_name in ["unet+fullcolor", "unet+singlecolor", "UNet+SingleColor_w_EC".lower(), "e2e_unet".lower(), "tmp7"]:
            self.scale_amp = torch.nn.Parameter(torch.ones((1, self.C, 1, 1)), requires_grad=False)

        # UNet+FullColor
        if self.net_name == "unet+fullcolor":
            print(net_name)
            print(color)
            self.InitialPhase = InitialPhaseUnet(in_channels=4, out_channels=3, num_down=5, num_features_init=34, max_features=34*2**5)
            self.PhaseOnly = FinalPhaseOnlyUnet(in_channels=6, out_channels=3, num_down=5, num_features_init=34, max_features=34*2**5)
            self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=1)

        # UNet+SingleColor
        if self.net_name == "unet+singlecolor":
            print(net_name)
            print(color)

            self.InitialPhase = InitialPhaseUnet(in_channels=2, out_channels=1, num_down=4, num_features_init=36, max_features=36*2**5)
            self.PhaseOnly = FinalPhaseOnlyUnet(in_channels=2, out_channels=1, num_down=4, num_features_init=36, max_features=36*2**5)

            # self.InitialPhase = InitialPhaseUnet(in_channels=2, out_channels=1, num_down=5, num_features_init=16, max_features=16*2**5)
            # self.PhaseOnly = FinalPhaseOnlyUnet(in_channels=2, out_channels=1, num_down=5, num_features_init=16, max_features=16*2**5)

            self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=1)

        if self.net_name == "UNet+SingleColor_w_EC".lower():
            print(net_name)
            print(color)

            self.InitialPhase = InitialPhaseUnet(in_channels=2, out_channels=1, num_down=4, num_features_init=36,
                                                 max_features=36 * 2 ** 4)
            self.PhaseOnly = FinalPhaseOnlyUnet(in_channels=2, out_channels=1, num_down=4, num_features_init=36,
                                                max_features=36 * 2 ** 4)
            self.ErrorComp = ErrorCompUnet(in_channels=2, out_channels=2, num_down=2, num_features_init=16,
                                                            max_features=16 * 2 ** 2)
            self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=1)

        # YNet+SingleColor
        if self.net_name == "ynet+singlecolor":
            print(net_name)
            print(color)
            self.intensity = Intensity(self.C)
            self.InitialPhase = InitialPhaseYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=4, initial_channel=16, bilinear=False)
            self.PhaseOnly = FinalPhaseOnlyYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=4, initial_channel=16, bilinear=False)
            self.ErrorComp = ErrorCompYnet(in_channels0=1, in_channels1=1, out_channels=2, num_down=2, initial_channel=16, bilinear=False)
            self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=1)

        # YNet+FullColor
        if self.net_name == "ynet+fullcolor":
            print(net_name)
            print(color)
            self.intensity = Intensity(self.C)
            self.InitialPhase = InitialPhaseYnet(in_channels0=3, in_channels1=1, out_channels=3, num_down=4, initial_channel=32, bilinear=False)
            self.PhaseOnly = FinalPhaseOnlyYnet(in_channels0=3, in_channels1=3, out_channels=3, num_down=4, initial_channel=32, bilinear=False)
            self.ErrorComp = ErrorCompYnet(in_channels0=3, in_channels1=3, out_channels=6, num_down=2, initial_channel=16, bilinear=False)
            self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=1)

        # YNet+SingleColor_wo_EC
        if self.net_name == "YNet+SingleColor_wo_EC".lower():
            print(net_name)
            print(color)
            self.intensity = Intensity(self.C)
            self.InitialPhase = InitialPhaseYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=4,
                                                 initial_channel=16, bilinear=False)
            self.PhaseOnly = FinalPhaseOnlyYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=4,
                                                initial_channel=16, bilinear=False)
            self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=1)

        # YNet+SingleColor_wo_EC_inte(2)
        if self.net_name == "YNet+SingleColor_wo_EC_inte(2)".lower():
            print(net_name)
            print(color)
            self.intensity = Intensity(self.C)
            self.InitialPhase = InitialPhaseYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=4,
                                                 initial_channel=16, bilinear=False)
            self.PhaseOnly = FinalPhaseOnlyYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=4,
                                                initial_channel=16, bilinear=False)
            self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=2)

        # YNet+SingleColor_wo_EC_inte(4)
        if self.net_name == "YNet+SingleColor_wo_EC_inte(4)".lower():
            print(net_name)
            print(color)
            self.intensity = Intensity(self.C)
            self.InitialPhase = InitialPhaseYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=4,
                                                 initial_channel=16, bilinear=False)
            self.PhaseOnly = FinalPhaseOnlyYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=4,
                                                initial_channel=16, bilinear=False)
            self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=4)

        # SGD_supervised
        if self.net_name == "E2E_UNet".lower():
            print(net_name)
            print(color)
            self.PhaseOnly = FinalPhaseOnlyUnet(in_channels=2, out_channels=1, num_down=5, num_features_init=64, max_features=64*2**5)
            self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=1)

    def forward(self, rgbd):
        # UNet + FullColor
        if self.net_name == "unet+fullcolor":
            # mid_depth plane target phase generation
            tar_phase_mid = self.InitialPhase(rgbd)  # N3HW

            # target volume focal stack amplitude generation
            focal_stack = torch.cat([self.DeepFocus(rgbd[:, (0, 3), ...])[:, :, None, ...],
                                     self.DeepFocus(rgbd[:, (1, 3), ...])[:, :, None, ...],
                                     self.DeepFocus(rgbd[:, (2, 3), ...])[:, :, None, ...]], dim=2)[:, self.fs_index.tolist(), ...]   # ND3HW
            # focal_stack = norm(focal_stack, data_format="chw")

            # mid_depth plane target amplitude
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)   # N3HW

            # mid_depth back propagate to slm & phase-only encode
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]   # N3HW
            slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1)   # N6HW
            slm_phase_only = self.PhaseOnly(slm_amp_phs)  # N3HW

            return slm_phase_only, focal_stack  # N3HW, N6HW

        # # UNet+SingleColor
        if self.net_name == "unet+singlecolor":
            # mid_depth plane target phase generation
            tar_phase_mid = self.InitialPhase(rgbd)  # N1HW

            # target volume focal stack amplitude generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]   # ND1HW

            # mid_depth plane target amplitude
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)   # N1HW

            # mid_depth back propagate to slm & phase-only encode
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]   # N1HW
            slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1)   # N2HW
            slm_phase_only = self.PhaseOnly(slm_amp_phs)  # N1HW

            return slm_phase_only, focal_stack  # N1HW, ND1HW

        if self.net_name == "UNet+SingleColor_w_EC".lower():
            # mid_depth plane target phase generation
            tar_phase_mid = self.InitialPhase(rgbd)  # N1HW

            # target volume focal stack amplitude generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            # mid_depth plane target amplitude
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW

            # mid_depth back propagate to slm & phase-only encode
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0]  # N1HW
            slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1) + \
                          self.ErrorComp(torch.concat([torch.abs(tar_cpx), torch.angle(tar_cpx)], dim=1))  # N2HW
            slm_phase_only = self.PhaseOnly(slm_amp_phs)  # N1HW

            return slm_phase_only, focal_stack  # N1HW, ND1HW

        # YNet+SingleColor
        if self.net_name == "ynet+singlecolor":
            rgb = rgbd[:, :self.C, ...]  # channel N1HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW

            # laser intensity ratio
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # mid plane phase
            tar_phase_mid = self.InitialPhase(rgb, d)  # N1HW

            # focal stack generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            # Perform complex propagation only when not exporting to ONNX
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]

            # error comp
            slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1) + \
                          self.ErrorComp(torch.abs(tar_cpx), torch.angle(tar_cpx))

            # phase only encode
            # slm_phase_only = self.mutiframe(self.PhaseOnly(slm_amp_phs[:, :1, ...], slm_amp_phs[:, 1:2, ...]))  # NFHW
            slm_phase_only = self.PhaseOnly(slm_amp_phs[:, :1, ...], slm_amp_phs[:, 1:2, ...])  # N1HW

            return slm_phase_only, focal_stack  # N1HW ND1HW

        # YNet+FullColor
        if self.net_name == "ynet+fullcolor":
            rgb = rgbd[:, :self.C, ...]  # channel N3HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW
            # pe0 = torch.concat([d, self.positional_encoding(d, L=3)], dim=1)  # N15HW

            # slm field intensity
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # mid_depth plane target phase generation
            tar_phase_mid = self.InitialPhase(rgb, d)  # N3HW

            # target volume focal stack amplitude generation
            focal_stack = torch.cat([self.DeepFocus(rgbd[:, (0, 3), ...])[:, :, None, ...],
                                     self.DeepFocus(rgbd[:, (1, 3), ...])[:, :, None, ...],
                                     self.DeepFocus(rgbd[:, (2, 3), ...])[:, :, None, ...]], dim=2)[:, self.fs_index.tolist(), ...]  # ND3HW

            # mid_depth plane target amplitude
            focal_mid = focal_stack[:, self.N_mid, ...]  # N3HW
            tar_cpx = focal_mid * torch.exp(1j * tar_phase_mid)  # N3HW

            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]  # N3HW

            # error comp + phase only encode
            slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1) + \
                          self.ErrorComp(torch.abs(tar_cpx), torch.angle(tar_cpx))
            # slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1)
            slm_phase_only = self.PhaseOnly(slm_amp_phs[:, :3, ...], slm_amp_phs[:, 3:6, ...])  # N3HW
            # slm_phase_only = self.PhaseOnly(torch.abs(slm_cpx), torch.angle(slm_cpx))  # N3HW

            return slm_phase_only, focal_stack  # N3HW

        # YNet+SingleColor_wo_EC
        if self.net_name == "YNet+SingleColor_wo_EC".lower():
            rgb = rgbd[:, :self.C, ...]  # channel N1HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW

            # laser intensity ratio
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., None, None]

            # mid plane phase
            # torch.cuda.synchronize()
            # a = time.time()
            tar_phase_mid = self.InitialPhase(rgb, d)  # N1HW
            # torch.cuda.synchronize()
            # print(f"InitialPhase:{(time.time()-a)*1000}")

            # focal stack generation
            # torch.cuda.synchronize()
            # b = time.time()
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW
            # torch.cuda.synchronize()
            # print(f"deepfocus:{(time.time()-b)*1000}")

            # Perform complex propagation only when not exporting to ONNX
            # torch.cuda.synchronize()
            # c = time.time()
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]
            # torch.cuda.synchronize()
            # print(f"propagation:{(time.time()-c)*1000}")

            # phase only encode
            # torch.cuda.synchronize()
            # d = time.time()
            slm_phase_only = self.PhaseOnly(torch.abs(slm_cpx), torch.angle(slm_cpx))  # N1HW
            # torch.cuda.synchronize()
            # print(f"phase_only:{(time.time()-d)*1000}")

            return slm_phase_only, focal_stack  # N1HW ND1HW

        # YNet+SingleColor_wo_EC_inte(2)
        if self.net_name == "YNet+SingleColor_wo_EC_inte(2)".lower():
            rgb = rgbd[:, :self.C, ...]  # channel N1HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW

            # laser intensity ratio
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # mid plane phase
            tar_phase_mid = self.InitialPhase(rgb, d)  # N1HW

            # focal stack generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            # Perform complex propagation only when not exporting to ONNX
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0,...]

            # phase only encode
            slm_phase_only = self.PhaseOnly(torch.abs(slm_cpx), torch.angle(slm_cpx))  # N1HW

            return slm_phase_only, focal_stack  # N1HW ND1HW

        # YNet+SingleColor_wo_EC_inte(4)
        if self.net_name == "YNet+SingleColor_wo_EC_inte(4)".lower():
            rgb = rgbd[:, :self.C, ...]  # channel N1HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW

            # laser intensity ratio
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # mid plane phase
            tar_phase_mid = self.InitialPhase(rgb, d)  # N1HW

            # focal stack generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            # Perform complex propagation only when not exporting to ONNX
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0,
                      ...]

            # phase only encode
            slm_phase_only = self.PhaseOnly(torch.abs(slm_cpx), torch.angle(slm_cpx))  # N1HW

            return slm_phase_only, focal_stack  # N1HW ND1HW

        # UNet + FullColor
        if self.net_name == "E2E_UNet".lower():
            # mid_depth plane target phase generation
            slm_phase_only = self.PhaseOnly(rgbd)  # N1HW

            # target volume focal stack amplitude generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]   # ND1HW

            return slm_phase_only, focal_stack  # N3HW, N6HW

        # PSNR_SSIM_Figure
        if self.net_name == "PSNR_SSIM_Figure":
            rgb = rgbd[:, :self.C, ...]  # channel N1HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW

            # laser intensity ratio
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # mid plane phase
            tar_phase_mid = self.InitialPhase(rgb, d)  # N1HW

            # focal stack generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            # Perform complex propagation only when not exporting to ONNX
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW
            # slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]
            #
            # # error comp
            # slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1) + \
            #               self.ErrorComp(torch.abs(tar_cpx), torch.angle(tar_cpx))
            #
            # # phase only encode
            # # slm_phase_only = self.mutiframe(self.PhaseOnly(slm_amp_phs[:, :1, ...], slm_amp_phs[:, 1:2, ...]))  # NFHW
            # slm_phase_only = self.PhaseOnly(slm_amp_phs[:, :1, ...], slm_amp_phs[:, 1:2, ...])  # N1HW

            return focal_stack, tar_cpx  # N1HW ND1HW

        if self.net_name == "tmp2":
            rgb = rgbd[:, :self.C, ...]  # channel N1HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW

            # laser intensity ratio
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # mid_depth plane target phase generation
            tar_phase_mid = self.InitialPhase(rgbd)  # N1HW

            # target volume focal stack amplitude generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            # mid_depth plane target amplitude
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW

            # mid_depth back propagate to slm & phase-only encode
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0]  # N1HW
            slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1) + \
                          self.ErrorComp(torch.concat([torch.abs(tar_cpx), torch.angle(tar_cpx)], dim=1))  # N2HW
            slm_phase_only = self.mutiframe(self.PhaseOnly(slm_amp_phs))  # N1HW

            return slm_phase_only, focal_stack  # N1HW ND1HW

        if self.net_name == "tmp3":
            rgb = rgbd[:, :self.C, ...]  # channel N1HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW

            # laser intensity ratio
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # focal stack generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            # mid plane phase
            tar_phase_mid_multiframe = self.InitialPhase(rgb, d)  # N1HW
            num_frame = tar_phase_mid_multiframe.shape[1] // self.C
            phase_only = []
            for i in range(num_frame):
                tar_phase_mid = tar_phase_mid_multiframe[:, i*self.C:(i+1)*self.C, ...]

                # Perform complex propagation only when not exporting to ONNX
                tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW
                slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]

                # error comp
                slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1) + \
                              self.ErrorComp(torch.abs(tar_cpx), torch.angle(tar_cpx))

                # phase only encode
                # slm_phase_only = self.mutiframe(self.PhaseOnly(slm_amp_phs[:, :1, ...], slm_amp_phs[:, 1:2, ...]))  # NFHW
                slm_phase_only = self.PhaseOnly(slm_amp_phs[:, :1, ...], slm_amp_phs[:, 1:2, ...])  # N1HW
                phase_only.append(slm_phase_only)

            return torch.concat(phase_only, dim=1), focal_stack  # N1HW ND1HW

        if self.net_name == "tmp4":
            rgb = rgbd[:, :self.C, ...]  # channel N1HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW

            # laser intensity ratio
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # focal stack generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            # mid plane phase
            tar_phase_mid_multiframe = self.InitialPhase(rgb, d)  # N1HW
            num_frame = tar_phase_mid_multiframe.shape[1] // self.C
            phase_only = []
            for i in range(num_frame):
                tar_phase_mid = tar_phase_mid_multiframe[:, i*self.C:(i+1)*self.C, ...]

                # Perform complex propagation only when not exporting to ONNX
                tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW
                slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]

                # error comp
                slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1) + \
                              self.ErrorComp(torch.abs(tar_cpx), torch.angle(tar_cpx))

                # phase only encode
                # slm_phase_only = self.mutiframe(self.PhaseOnly(slm_amp_phs[:, :1, ...], slm_amp_phs[:, 1:2, ...]))  # NFHW
                slm_phase_only = self.PhaseOnly(slm_amp_phs[:, :1, ...], slm_amp_phs[:, 1:2, ...])  # N1HW
                phase_only.append(slm_phase_only)

            return (torch.concat(phase_only, dim=1), focal_stack,
                    focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid_multiframe))  # N1HW ND1HW

        if self.net_name == "tmp5":
            rgb = rgbd[:, :self.C, ...]  # channel N1HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW

            # laser intensity ratio
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # focal stack generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            # mid plane phase
            tar_phase_depths = self.InitialPhase(rgb, d)  # N1HW
            num_depths = tar_phase_depths.shape[1] // self.C
            phase_only = []
            amplitude = 0
            phase = 0
            for i in range(num_depths):
                tar_phase_depth_i = tar_phase_depths[:, i*self.C:(i+1)*self.C, ...]

                # Perform complex propagation only when not exporting to ONNX
                tar_cpx_depth_i = focal_stack[:, i, ...] * torch.exp(1j * tar_phase_depth_i)  # N1HW
                slm_cpx_depth_i = self.propagator(tar_cpx_depth_i, -self.distance[i], band_limited=self.band_limited)[:, 0, ...]

                if i == 0:
                    amplitude = torch.abs(slm_cpx_depth_i)
                    phase = torch.angle(slm_cpx_depth_i)
                else:
                    amplitude = torch.concat([amplitude, torch.abs(slm_cpx_depth_i)], dim=1)
                    phase = torch.concat([phase, torch.angle(slm_cpx_depth_i)], dim=1)

            # phase only encode
            # slm_phase_only = self.mutiframe(self.PhaseOnly(slm_amp_phs[:, :1, ...], slm_amp_phs[:, 1:2, ...]))  # NFHW
            slm_phase_only = self.PhaseOnly(amplitude, phase)  # N1HW
            phase_only.append(slm_phase_only)

            # return (torch.concat(phase_only, dim=1), focal_stack,
            #         focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid_multiframe))  # N1HW ND1HW
            return (torch.concat(phase_only, dim=1), focal_stack, 0)   # N1HW ND1HW

        if self.net_name == "tmp6":
            rgb = rgbd[:, :self.C, ...]  # channel N1HW
            d = rgbd[:, -1, None, ...]  # depth   N1HW

            # laser intensity ratio
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # mid plane phase
            tar_phase_mid = self.InitialPhase(rgb, d)  # N1HW

            # focal stack generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            # Perform complex propagation only when not exporting to ONNX
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]

            # phase only encode
            slm_phase_only = self.PhaseOnly(torch.real(slm_cpx), torch.imag(slm_cpx))  # N1HW

            return slm_phase_only, focal_stack  # N1HW ND1HW

        if self.net_name == "tmp7":
            # mid_depth plane target phase generation
            tar_phase_mid = self.InitialPhase(rgbd)  # N1HW

            # target volume focal stack amplitude generation
            focal_stack = self.DeepFocus(rgbd)[:, self.fs_index.tolist(), None, ...]   # ND1HW

            # mid_depth plane target amplitude
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)   # N1HW

            # mid_depth back propagate to slm & phase-only encode
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]   # N1HW
            slm_amp_phs = torch.concat([torch.real(slm_cpx), torch.imag(slm_cpx)], dim=1)   # N2HW
            slm_phase_only = self.PhaseOnly(slm_amp_phs)  # N1HW

            return slm_phase_only, focal_stack  # N1HW, ND1HW

    def mfholo2focalstack_poh(self, slm_phase_only):
        frame_num = slm_phase_only.shape[1] // self.C
        focal = []
        for i in range(frame_num):
            slm_phase_i = slm_phase_only[:, i * self.C:(i + 1) * self.C, ...]
            focal_i = []
            for d in self.distance:
                if self.checkpoint:
                    focal_i.append(
                        checkpoint(self.fieldprop, self.scale_amp * torch.exp(1j * slm_phase_i), d, self.band_limited,
                                   use_reentrant=False))
                else:
                    focal_i.append(self.fieldprop(self.scale_amp * torch.exp(1j * slm_phase_i), d, self.band_limited))  # N1CHW
            focal.append(torch.cat(focal_i, dim=1))  #NDCHW
        # return torch.stack(focal, dim=0).mean(dim=0)  # NDCHW
        return torch.stack(focal, dim=0), torch.stack(focal, dim=0).mean(dim=0)    # FNDCHW


    def holo2focalstack_poh(self, slm_phase_only):
        focal = []
        for d in self.distance:
            if self.checkpoint:
                focal.append(
                    checkpoint(self.fieldprop, self.scale_amp * torch.exp(1j * slm_phase_only), d, self.band_limited,
                               use_reentrant=False))
            else:
                focal.append(self.fieldprop(self.scale_amp * torch.exp(1j * slm_phase_only), d, self.band_limited))
        return torch.concat(focal, dim=1)  #ND1HW

    def fieldprop(self, field, d, band_limited):
        return torch.abs(self.propagator(field, d, band_limited=band_limited))  #N11HW

    def loadandFreezeDeepFocus(self, pkt_dir, map="cuda"):
        self.DeepFocus.load_state_dict(torch.load(pkt_dir, map_location=map, weights_only=False))
        for param in self.DeepFocus.parameters():
            param.requires_grad = False

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                torch.nn.init.kaiming_normal_(m.weight.data)
                m.bias.data.zero_()

class RenderTransHolo(nn.Module):
    def __init__(self, propagator, depth, fs_index, net_name="UNet+FullColor", N_mid=19, color="rgb"):
        super(RenderTransHolo, self).__init__()
        self.propagator = propagator
        self.fs_index = fs_index
        self.N = len(fs_index)
        self.N_mid = N_mid
        self.distance = depth
        self.band_limited = True
        self.checkpoint = False
        self.color = color
        self.C = 1 if self.color.upper() in ["R", "G", "B"] else 3
        self.net_name = net_name.lower()
        if self.net_name in ["unet+fullcolor", "unet+singlecolor", "UNet+SingleColor_w_EC".lower(), "e2e_unet".lower(), "tmp7"]:
            self.scale_amp = torch.nn.Parameter(torch.ones((1, self.C, 1, 1)), requires_grad=False)

        # YNet+SingleColor_wo_EC
        if self.net_name == "YNet+SingleColor_wo_EC_fsinput".lower():
            print(net_name)
            print(color)
            self.intensity = Intensity(self.C)
            # self.InitialPhase = InitialPhaseYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=4,
            #                                      initial_channel=16, bilinear=False)
            self.InitialPhase = InitialPhaseUnet(in_channels=len(self.fs_index.tolist()), out_channels=1, num_down=4, num_features_init=36, max_features=36*2**5)
            self.PhaseOnly = FinalPhaseOnlyYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=4,
                                                initial_channel=16, bilinear=False)
            self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=1)

            # self.InitialPhase = InitialPhaseUnet(in_channels=len(self.fs_index.tolist()), out_channels=1, num_down=5, num_features_init=36, max_features=36*2**5)
            # self.PhaseOnly = FinalPhaseOnlyYnet(in_channels0=1, in_channels1=1, out_channels=1, num_down=5,
            #                                     initial_channel=18, bilinear=False)
            # self.DeepFocus = DeepFocusModel(input_dim=2, output_dim=40, interleave_rate=1)

    def forward(self, rgbd_trans, rgbd_non_trans, alpha):
        # YNet+SingleColor_wo_EC
        if self.net_name == "YNet+SingleColor_wo_EC_fsinput".lower():
            # laser intensity ratio
            alpha_map = self.obtain_alpha(rgbd_trans[:, :self.C], cdim=1, alpha_value=alpha, threshold=15/255.)
            rgb = rgbd_trans[:, :self.C] * alpha_map + rgbd_non_trans[:, :self.C] * (1 - alpha_map)
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., torch.newaxis, torch.newaxis]

            # focal stack generation
            focal_stack_trans = self.DeepFocus(rgbd_trans)[:, self.fs_index.tolist(), None, ...]  # ND1HW
            focal_stack_non_trans = self.DeepFocus(rgbd_non_trans)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            alpha_map = self.obtain_alpha(focal_stack_trans, cdim=2, alpha_value=alpha, threshold=15/255.)
            focal_stack = focal_stack_trans * alpha_map + focal_stack_non_trans * (1 - alpha_map)

            # mid plane phase
            tar_phase_mid = self.InitialPhase(focal_stack[:, :, 0, ...])

            # Perform complex propagation only when not exporting to ONNX
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]

            # phase only encode
            slm_phase_only = self.PhaseOnly(torch.abs(slm_cpx), torch.angle(slm_cpx))  # N1HW

            return slm_phase_only, focal_stack  # N1HW ND1HW
        return None

    def inference(self, rgbd_trans, rgbd_non_trans, alpha):
        # YNet+SingleColor_wo_EC
        if self.net_name == "YNet+SingleColor_wo_EC_fsinput".lower():
            # laser intensity ratio
            alpha_map = self.obtain_alpha(rgbd_trans[:, :self.C], cdim=1, alpha_value=alpha, threshold=25/255.)
            rgb = rgbd_trans[:, :self.C] * alpha_map + rgbd_non_trans[:, :self.C] * (1 - alpha_map)
            self.scale_amp = self.intensity(torch.mean(rgb, dim=(2, 3)))[..., None, None]

            # focal stack generation
            focal_stack_trans = self.DeepFocus(rgbd_trans)[:, self.fs_index.tolist(), None, ...]  # ND1HW
            focal_stack_non_trans = self.DeepFocus(rgbd_non_trans)[:, self.fs_index.tolist(), None, ...]  # ND1HW

            alpha_map = self.obtain_alpha(focal_stack_trans, cdim=2, alpha_value=alpha, threshold=25/255.)
            focal_stack = focal_stack_trans * alpha_map + focal_stack_non_trans * (1 - alpha_map)

            # mid plane phase
            tar_phase_mid = self.InitialPhase(focal_stack[:, :, 0, ...])
            # import cv2
            # cv2.imwrite(f"./tmp/target_phase_{self.color}.png", (tar_phase_mid[0,0].detach().cpu().numpy()%(2*np.pi))/(2*np.pi)*255)

            # Perform complex propagation only when not exporting to ONNX
            tar_cpx = focal_stack[:, self.N_mid, ...] * torch.exp(1j * tar_phase_mid)  # N1HW
            slm_cpx = self.propagator(tar_cpx, -self.distance[self.N_mid], band_limited=self.band_limited)[:, 0, ...]
            # cv2.imwrite(f"./tmp/slm_amp_{self.color}.png", torch.abs(slm_cpx)[0,0].detach().cpu().numpy()*500)
            # cv2.imwrite(f"./tmp/slm_phs_{self.color}.png", (torch.angle(slm_cpx)[0,0].detach().cpu().numpy()%(2*np.pi))/(2*np.pi)*255)


            # phase only encode
            slm_phase_only = self.PhaseOnly(torch.abs(slm_cpx), torch.angle(slm_cpx))  # N1HW
            # cv2.imwrite(f"./tmp/slm_phase_only_{self.color}.png", (slm_phase_only[0,0].detach().cpu().numpy()%(2*np.pi))/(2*np.pi)*255)

            return slm_phase_only, focal_stack  # N1HW ND1HW
        return None

    def obtain_alpha(self, img, cdim, alpha_value=0.5, threshold=10 / 255.):
        # img: [N, 40, C, H, W] or [N, C, H, W]
        # alpha_map: [N, 40, 1, H, W]
        if len(img.shape) == 4:
            alpha_value = alpha_value[..., None, None, None]
        elif len(img.shape) == 5:
            alpha_value = alpha_value[..., None, None, None, None]
        alpha_map = (torch.mean(img, dim=cdim, keepdim=True) > threshold).float() * alpha_value

        return alpha_map

    def mfholo2focalstack_poh(self, slm_phase_only):
        frame_num = slm_phase_only.shape[1] // self.C
        focal = []
        for i in range(frame_num):
            slm_phase_i = slm_phase_only[:, i * self.C:(i + 1) * self.C, ...]
            focal_i = []
            for d in self.distance:
                if self.checkpoint:
                    focal_i.append(
                        checkpoint(self.fieldprop, self.scale_amp * torch.exp(1j * slm_phase_i), d, self.band_limited,
                                   use_reentrant=False))
                else:
                    focal_i.append(self.fieldprop(self.scale_amp * torch.exp(1j * slm_phase_i), d, self.band_limited))  # N1CHW
            focal.append(torch.cat(focal_i, dim=1))  #NDCHW
        # return torch.stack(focal, dim=0).mean(dim=0)  # NDCHW
        return torch.stack(focal, dim=0), torch.stack(focal, dim=0).mean(dim=0)    # FNDCHW

    def holo2focalstack_poh(self, slm_phase_only):
        focal = []
        for d in self.distance:
            if self.checkpoint:
                focal.append(
                    checkpoint(self.fieldprop, self.scale_amp * torch.exp(1j * slm_phase_only), d, self.band_limited,
                               use_reentrant=False))
            else:
                focal.append(self.fieldprop(self.scale_amp * torch.exp(1j * slm_phase_only), d, self.band_limited))
        return torch.concat(focal, dim=1)  #ND1HW

    def fieldprop(self, field, d, band_limited):
        return torch.abs(self.propagator(field, d, band_limited=band_limited))  #N11HW

    def loadandFreezeDeepFocus(self, pkt_dir, map="cuda"):
        self.DeepFocus.load_state_dict(torch.load(pkt_dir, map_location=map, weights_only=False))
        for param in self.DeepFocus.parameters():
            param.requires_grad = False

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight.data)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                torch.nn.init.kaiming_normal_(m.weight.data)
                m.bias.data.zero_()

class LFRenderHolo(nn.Module):
    def __init__(self, propagator,
                 sparseView_list, supervision_list, onvelView_deepfocus_list,
                 numInputViews, numTotalXview, numTotalYview,
                 n_fft, hop_length, win_length,
                 depth, net_name="UNet+FullColor", color="rgb"):
        super(LFRenderHolo, self).__init__()
        self.propagator = propagator
        self.numInputViews = numInputViews
        self.numTotalXview = numTotalXview
        self.numTotalYview = numTotalYview
        self.numTotalViews = numTotalXview * numTotalYview
        self.numSupViews = len(supervision_list)
        self.sparseView_list = sparseView_list
        self.outputView_deepfocus_list = onvelView_deepfocus_list
        self.supervision_list = supervision_list
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.distance = depth
        self.band_limited = True
        self.checkpoint = False
        self.color = color
        self.C = 1 if self.color.upper() in ["R", "G", "B"] else 3
        self.net_name = net_name.lower()
        # if self.net_name in ["unet+fullcolor", "unet+singlecolor", "UNet+SingleColor_w_EC".lower(), "e2e_unet".lower(), "tmp7"]:
        # self.scale_amp = torch.nn.Parameter(torch.ones((1, self.C, 1, 1)), requires_grad=False)
        self.scale_amp = torch.ones((1, self.C, 1, 1)).to(propagator.gpu_id)

        # UNet+SingleColor
        print(net_name)
        print(color)

        # self.InitialPhase = InitialPhaseUnet(in_channels=self.numSupViews, out_channels=2, num_down=3, num_features_init=16, max_features=16*2**3)
        # self.InitialPhase = InitialPhaseUnet(in_channels=numInputViews*2, out_channels=2, num_down=4, num_features_init=48, max_features=48*2**4)
        # self.InitialPhase = InitialPhaseYnet_lf(in_channels0=numInputViews, in_channels1=numInputViews, out_channels=self.numSupViews, num_down=4, initial_channel=48)
        # self.InitialPhase = InitialPhaseYnetFNO_lf(in_channels0=numInputViews, in_channels1=numInputViews, out_channels=self.numSupViews, num_down=4, initial_channel=36)
        self.InitialPhase = InitialPhaseUnet_lf(in_channels=numInputViews*2, out_channels=self.numSupViews, num_down=4, num_features_init=64, max_features=64*2**4)
        # self.InitialPhase = InitialPhaseUnet_lf(in_channels=self.numSupViews*2, out_channels=self.numSupViews, num_down=4, num_features_init=48, max_features=48*2**4)
        # self.InitialPhase = InitialPhaseUnet_lf(in_channels=self.numSupViews, out_channels=self.numSupViews, num_down=4, num_features_init=64, max_features=64 * 2 ** 4)
        # self.PhaseOnly = FinalPhaseOnlyUnet(in_channels=2, out_channels=1, num_down=4, num_features_init=36, max_features=36*2**4)
        self.PhaseOnly = FinalPhaseOnlyUnet_lf(in_channels=2, out_channels=1, num_down=4, num_features_init=64, max_features=64*2**4)
        self.DeepFocus = DeepFocusModel(input_dim=numInputViews*2, output_dim=self.numTotalViews - numInputViews, interleave_rate=1)

        # nn.init.constant_(self.InitialPhase.net[0].out_layer[-1].weight, 0.0)
        # if self.InitialPhase.net[0].out_layer[-1].bias is not None:
        #     nn.init.constant_(self.InitialPhase.net[0].out_layer[-1].bias, 0.0)

    def forward(self, sparse_lf_rgbd):
        # sparse_lf_rgbd shape (N, input_views*2, H, W)
        N, _, H, W = sparse_lf_rgbd.shape

        # mid_depth plane target phase generation
        dense_lf_phase = self.InitialPhase(sparse_lf_rgbd)  # (N, output_views, H, W)
        # dense_lf_phase = self.InitialPhase(sparse_lf_rgbd[:, :self.numInputViews], sparse_lf_rgbd[:, self.numInputViews:])  # (N, output_views, H, W)

        # # save mid phase
        # import cv2
        # for i in range(dense_lf_phase.shape[1]):
        #     phase = dense_lf_phase[0, i, ].detach().cpu().numpy()%(2*np.pi)/(2*np.pi)
        #     cv2.imwrite(f"./tmp/{i}_{self.color}.png", phase*255)

        # target volume focal stack amplitude generation
        dense_lf_amp = self.DeepFocus(sparse_lf_rgbd)   # (N, numOutputViews-numInputViews, H, W)
        dense_lf_amp_total = torch.zeros((N, self.numTotalViews, H, W), dtype=sparse_lf_rgbd.dtype, device=sparse_lf_rgbd.device)
        dense_lf_amp_total[:, self.sparseView_list] = sparse_lf_rgbd[:, :self.numInputViews]        # 将输入视图振幅直接拷贝到对应位置
        dense_lf_amp_total[:, self.outputView_deepfocus_list] = dense_lf_amp        # 将网络预测的新视图振幅填入输出视图位置
        dense_lf_amp_sup = dense_lf_amp_total[:, self.supervision_list]

        # dense_lf_amp_sup = sparse_lf_rgbd[:, :self.numInputViews]

        # # mid_depth plane target phase generation
        # dense_lf_phase = self.InitialPhase(dense_lf_amp_sup)  # (N, output_views, H, W)

        # mid_depth plane target amplitude
        dense_lf = dense_lf_amp_sup * torch.exp(1j * dense_lf_phase)   # (N, output_views, H, W)
        # dense_lf = dense_lf.reshape(N, H, W, self.numXview, self.numYview).unsqueeze(1)  # (N,1,H,W,U,V)
        dense_lf_re = torch.zeros(N, 1, H, W, self.n_fft[0], self.n_fft[1], dtype=torch.complex64, device=sparse_lf_rgbd.device)
        for i in range(self.n_fft[0]):
            for j in range(self.n_fft[1]):
                dense_lf_re[..., i, j] = dense_lf[:, self.n_fft[0]*i+j, None]

        # mid_depth back propagate to slm & phase-only encode
        target_cpx = lf2holo(dense_lf_re, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length)

        # # output = self.InitialPhase(dense_lf_amp_sup)
        # output = self.InitialPhase(sparse_lf_rgbd)
        # amp, phase = output[:, 0, None], output[:, 1, None]
        # target_cpx = amp*torch.exp(1j*phase)
        # dense_lf_re = holo2lf(target_cpx, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length)

        slm_cpx = self.propagator(target_cpx, -self.distance, band_limited=self.band_limited)[:, 0, ...]   # N1HW

        slm_amp_phs = torch.concat([torch.abs(slm_cpx), torch.angle(slm_cpx)], dim=1)   # N2HW
        slm_phase_only = self.PhaseOnly(slm_amp_phs)  # N1HW
        # self.scale_amp = torch.sqrt(torch.mean(torch.abs(slm_cpx)**2, dim=(2, 3), keepdim=True))

        return slm_phase_only, dense_lf_re  # N1HW, (N,1,H,W,U,V)

    def loadandFreezeDeepFocus(self, pkt_dir, map="cuda"):
        self.DeepFocus.load_state_dict(torch.load(pkt_dir, map_location=map, weights_only=False))
        for param in self.DeepFocus.parameters():
            param.requires_grad = False

    def mfholo2lf_poh(self, slm_phase_only):
        # 输入形状为 (N, C, totalViews, H, W)
        N, C, H, W = slm_phase_only.shape
        frame_num = slm_phase_only.shape[1] // self.C
        frames = []
        for i in range(frame_num):
            slm_phase_i = slm_phase_only[:, i * self.C:(i + 1) * self.C, ...]
            if self.checkpoint:
                rec_lf = checkpoint(self.fieldprop, self.scale_amp * torch.exp(1j * slm_phase_i), self.distance,
                                     self.band_limited, use_reentrant=False)
            else:
                rec_lf = self.fieldprop(self.scale_amp * torch.exp(1j * slm_phase_i), self.distance, self.band_limited)  # NCHWUV
            # frames.append(rec_lf.reshape(N, self.numXview*self.numYview, C, H, W))  # NCHWUV -> N U*V CHW
            rec_lf_list = []
            for x in range(self.numTotalXview):
                for y in range(self.numTotalYview):
                    rec_lf_list.append(rec_lf[..., x, y])
            frames.append(torch.stack(rec_lf_list, dim=1))
        return torch.stack(frames, dim=0), torch.stack(frames, dim=0).mean(dim=0)    # FNCHWUV, NCHWUV

    def holo2lf_poh(self, slm_phase_only):
        # 输入形状为 (N, C, totalViews, H, W)
        N, C, H, W = slm_phase_only.shape
        rec_lf = self.fieldprop(self.scale_amp*torch.exp(1j * slm_phase_only), self.distance, self.band_limited)  # N1HWUV
        # rec_lf = rec_lf.reshape(N, self.numXview*self.numYview, C, H, W)  # NCHWUV -> N U*V CHW
        rec_lf_views = []
        for x in range(self.n_fft[0]):
            for y in range(self.n_fft[1]):
                rec_lf_views.append(rec_lf[..., x, y])
        rec_lf = torch.stack(rec_lf_views, dim=1) # N U*V CHW
        return rec_lf

    def fieldprop(self, field, d, band_limited):
        propagation = self.propagator(field, d, band_limited=band_limited)[:, 0]    # N1HW
        lf = torch.abs(holo2lf(propagation, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length))  # N1HWUV
        return lf

    def gl(self, lf, lf_amp, num_iteration=15):
        lf_amp = lf_amp.reshape(-1, 512, 512, self.numTotalXview, self.numTotalYview).unsqueeze(1)
        for i in range(num_iteration):
            lf = holo2lf(lf2holo(lf))
            # if not i == num_iteration - 1:
            lf = lf_amp * torch.exp(1j * torch.angle(lf))
        return lf

def compute_speed(model, input_size, device, iteration=100):
    torch.cuda.set_device(device)
    # cudnn.benchmark = True

    model.eval()
    model = model.cuda()

    input = torch.randn(*input_size, device=device)

    for _ in range(50):
        model(input)

    print('=========Eval Forward Time=========')
    torch.cuda.synchronize()
    t_start = time.time()
    for _ in range(iteration):
        model(input)
    torch.cuda.synchronize()
    elapsed_time = time.time() - t_start

    speed_time = elapsed_time / iteration * 1000
    fps = iteration / elapsed_time

    print('Elapsed Time: [%.2f s / %d iter]' % (elapsed_time, iteration))
    print('Speed Time: %.2f ms / iter   FPS: %.2f' % (speed_time, fps))
    return speed_time, fps


if __name__ == '__main__':
    import numpy as np
    import torch._dynamo

    torch._dynamo.config.suppress_errors = True
    # Device configuration
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    from ptflops import get_model_complexity_info

    with torch.no_grad():
        # angular spectrum propagator
        WAVE_LENGTH_COLOR_R, WAVE_LENGTH_COLOR_G, WAVE_LENGTH_COLOR_B = 638 * 1e-9, 520 * 1e-9, 450 * 1e-9
        PIXEL_PITCH = 6.4 * 1e-6
        pixel_pitch = PIXEL_PITCH  # pixel pitch
        color = "r"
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
        propagator = Angular_Spectrum_Method(wave_length=wavelength,
                                             slm_resolution=(1024, 1024),  #  (row, column)
                                             pixel_pitch=pixel_pitch,
                                             gpu_id=device,
                                             linear_convolution=True)

        N = 8
        depth = np.linspace(start=0.003, stop=-0.003, num=N, dtype=np.float32)
        fs_index = np.linspace(start=0, stop=39, num=N, dtype=np.uint8)
        dp_focal_original = 1 / depth
        net_name = "YNet+SingleColor_wo_EC"
        model = RenderHolo(propagator=propagator, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N // 2 - 1, color=color).to(
            device)
        # model.loadandFreezeDeepFocus(os.path.join("./saved_models-lfs-new/", 'model_deepfocus.pth'), map=device)
        model.eval()

        # https://github.com/sovrasov/flops-counter.pytorch/issues/16
        flops, params = get_model_complexity_info(model, (C + 1, 1024, 1024), as_strings=True,
                                                  print_per_layer_stat=True)
        print('GMac: ', flops, 'params: ', params)

        compute_speed(model, (1, C + 1, 1024, 1024), device, 100)
        exit()


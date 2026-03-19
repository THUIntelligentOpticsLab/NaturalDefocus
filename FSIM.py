import math
from typing import Tuple, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F


def _to_tensor(img: Union[np.ndarray, torch.Tensor], device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Convert input image to 2D or 3D torch tensor (H x W or H x W x 3) with dtype float32.
    Supports NumPy arrays and torch.Tensor. Values are assumed in range [0, 255].
    """
    if isinstance(img, np.ndarray):
        t = torch.from_numpy(img)
    elif isinstance(img, torch.Tensor):
        t = img
    else:
        raise TypeError("image must be a numpy.ndarray or torch.Tensor")

    if t.dtype not in (torch.float32, torch.float64):
        t = t.float()

    if device is not None:
        t = t.to(device)

    # Ensure 2D or 3D (H, W) or (H, W, 3)
    if t.ndim == 2:
        return t
    elif t.ndim == 3 and t.shape[2] == 3:
        return t
    elif t.ndim == 3 and t.shape[0] == 3:
        # Convert from C x H x W -> H x W x C
        return t.permute(1, 2, 0).contiguous()
    else:
        raise ValueError("Unsupported image shape. Expected 2D (H, W) or 3D with 3 channels (H, W, 3).")


def _avg_downsample(x: torch.Tensor, stride: int) -> torch.Tensor:
    """
    Average downsample by factor stride using avg_pool2d.
    x: 2D tensor (H x W)
    """
    if stride <= 1:
        return x
    x4 = x.unsqueeze(0).unsqueeze(0)  # 1 x 1 x H x W
    y = F.avg_pool2d(x4, kernel_size=stride, stride=stride)
    return y.squeeze(0).squeeze(0)


def _conv2_same(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """
    2D convolution with 'same' output size using padding. x: 2D H x W, kernel: 2D kh x kw.
    """
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2
    x4 = x.unsqueeze(0).unsqueeze(0)  # N=1, C=1
    k4 = kernel.unsqueeze(0).unsqueeze(0)
    y = F.conv2d(x4, k4, padding=(pad_h, pad_w))
    return y.squeeze(0).squeeze(0)


def _fftshift(x: torch.Tensor) -> torch.Tensor:
    """
    fftshift for 2D tensors.
    """
    h, w = x.shape
    return torch.roll(torch.roll(x, shifts=(h // 2), dims=0), shifts=(w // 2), dims=1)


def _ifftshift(x: torch.Tensor) -> torch.Tensor:
    """
    ifftshift for 2D tensors.
    """
    h, w = x.shape
    return torch.roll(torch.roll(x, shifts=-(h // 2), dims=0), shifts=-(w // 2), dims=1)


def _real_pow_lam(x: torch.Tensor, lam: float) -> torch.Tensor:
    """
    Real part of x^lam for real x and fractional lam.
    For negative x: Re(x^lam) = |x|^lam * cos(pi * lam)
    Avoids NaNs when x < 0 and lam is non-integer.
    """
    base = torch.clamp(torch.abs(x), min=1e-12)
    mag = base ** lam
    cos_term = math.cos(math.pi * lam)
    factor = torch.where(x >= 0, torch.ones_like(x), torch.full_like(x, cos_term))
    return mag * factor


def lowpassfilter(sze: Tuple[int, int], cutoff: float, n: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Constructs a low-pass Butterworth filter (replicates MATLAB implementation).
    sze: (rows, cols)
    cutoff: 0..0.5
    n: integer >= 1
    Returns filter with frequency origin at corners (ifftshift applied).
    """
    rows, cols = int(sze[0]), int(sze[1])

    if cutoff < 0.0 or cutoff > 0.5:
        raise ValueError("cutoff frequency must be between 0 and 0.5")
    if int(n) != n or n < 1:
        raise ValueError("n must be an integer >= 1")

    # X/Y ranges normalized to +/- 0.5 (MATLAB-style handling of odd/even sizes)
    if cols % 2:
        xrange = torch.linspace(-(cols - 1) / 2.0, (cols - 1) / 2.0, cols, device=device) / (cols - 1)
    else:
        xrange = torch.linspace(-cols / 2.0, (cols / 2.0 - 1), cols, device=device) / cols

    if rows % 2:
        yrange = torch.linspace(-(rows - 1) / 2.0, (rows - 1) / 2.0, rows, device=device) / (rows - 1)
    else:
        yrange = torch.linspace(-rows / 2.0, (rows / 2.0 - 1), rows, device=device) / rows

    x, y = torch.meshgrid(yrange, xrange, indexing="ij")
    radius = torch.sqrt(x ** 2 + y ** 2)

    f = 1.0 / (1.0 + (radius / cutoff) ** (2 * n))
    f = _ifftshift(f)
    return f


def phasecong2(
    im: torch.Tensor,
    nscale: int = 4,
    norient: int = 4,
    minWaveLength: float = 6.0,
    mult: float = 2.0,
    sigmaOnf: float = 0.55,
    dThetaOnSigma: float = 1.2,
    k: float = 2.0,
    epsilon: float = 1e-4,
) -> torch.Tensor:
    """
    Phase congruency map (replicates MATLAB's phasecong2 for FSIM).
    im: 2D torch.Tensor, dtype float32/64, expected intensity image
    Returns: ResultPC as 2D torch.Tensor
    """
    device = im.device
    rows, cols = im.shape
    imagefft = torch.fft.fft2(im)

    zero = torch.zeros(rows, cols, device=device)

    # Precompute polar coordinate grids with MATLAB-style center handling
    if cols % 2:
        xrange = torch.linspace(-(cols - 1) / 2.0, (cols - 1) / 2.0, cols, device=device) / (cols - 1)
    else:
        xrange = torch.linspace(-cols / 2.0, (cols / 2.0 - 1), cols, device=device) / cols

    if rows % 2:
        yrange = torch.linspace(-(rows - 1) / 2.0, (rows - 1) / 2.0, rows, device=device) / (rows - 1)
    else:
        yrange = torch.linspace(-rows / 2.0, (rows / 2.0 - 1), rows, device=device) / rows

    x, y = torch.meshgrid(yrange, xrange, indexing="ij")
    radius = torch.sqrt(x ** 2 + y ** 2)
    theta = torch.atan2(-y, x)
    radius = _ifftshift(radius)
    theta = _ifftshift(theta)
    radius[0, 0] = 1.0

    sintheta = torch.sin(theta)
    costheta = torch.cos(theta)

    # Low-pass filter
    lp = lowpassfilter((rows, cols), 0.45, 15, device=device)

    # Radial log-Gabor filters
    logGabor = []
    for s in range(nscale):
        wavelength = minWaveLength * (mult ** s)
        fo = 1.0 / wavelength
        logRad = torch.log(radius / fo)
        logG = torch.exp(-(logRad ** 2) / (2.0 * (math.log(sigmaOnf) ** 2)))
        logG = logG * lp
        logG[0, 0] = 0.0
        logGabor.append(logG)

    # Angular spread functions for orientations
    thetaSigma = math.pi / norient / dThetaOnSigma
    spread = []
    for o in range(norient):
        angl = (o) * math.pi / norient
        ds = sintheta * math.cos(angl) - costheta * math.sin(angl)
        dc = costheta * math.cos(angl) + sintheta * math.sin(angl)
        dtheta = torch.abs(torch.atan2(ds, dc))
        spread.append(torch.exp(-(dtheta ** 2) / (2.0 * thetaSigma ** 2)))

    EnergyAll = torch.zeros(rows, cols, device=device)
    AnAll = torch.zeros(rows, cols, device=device)

    # Pre-alloc for noise estimation filters
    ifftFilterArray = [torch.zeros(rows, cols, device=device) for _ in range(nscale)]

    for o in range(norient):
        sumE_ThisOrient = torch.zeros(rows, cols, device=device)
        sumO_ThisOrient = torch.zeros(rows, cols, device=device)
        sumAn_ThisOrient = torch.zeros(rows, cols, device=device)
        Energy = torch.zeros(rows, cols, device=device)

        maxAn = None
        EM_n = 0.0

        EO = []
        for s in range(nscale):
            filt = logGabor[s] * spread[o]
            ifftFilt = torch.real(torch.fft.ifft2(torch.complex(filt, torch.zeros_like(filt)))) * math.sqrt(rows * cols)
            ifftFilterArray[s] = ifftFilt
            # Convolve image in frequency domain: multiply FFT by filter
            eo = torch.fft.ifft2(imagefft * torch.complex(filt, torch.zeros_like(filt)))
            EO.append(eo)

            An = torch.abs(eo)
            sumAn_ThisOrient = sumAn_ThisOrient + An
            sumE_ThisOrient = sumE_ThisOrient + torch.real(eo)
            sumO_ThisOrient = sumO_ThisOrient + torch.imag(eo)

            if s == 0:
                EM_n = torch.sum(filt ** 2).item()
                maxAn = An.clone()
            else:
                maxAn = torch.maximum(maxAn, An)

        XEnergy = torch.sqrt(sumE_ThisOrient ** 2 + sumO_ThisOrient ** 2) + epsilon
        MeanE = sumE_ThisOrient / XEnergy
        MeanO = sumO_ThisOrient / XEnergy

        for s in range(nscale):
            E = torch.real(EO[s])
            O = torch.imag(EO[s])
            Energy = Energy + E * MeanE + O * MeanO - torch.abs(E * MeanO - O * MeanE)

        # Noise compensation
        eo0 = EO[0]
        E2n = torch.abs(eo0) ** 2
        medianE2n = torch.median(E2n.view(-1)).item()
        meanE2n = -medianE2n / math.log(0.5)
        noisePower = meanE2n / EM_n

        EstSumAn2 = torch.zeros(rows, cols, device=device)
        for s in range(nscale):
            EstSumAn2 = EstSumAn2 + ifftFilterArray[s] ** 2

        EstSumAiAj = torch.zeros(rows, cols, device=device)
        for si in range(nscale - 1):
            for sj in range(si + 1, nscale):
                EstSumAiAj = EstSumAiAj + ifftFilterArray[si] * ifftFilterArray[sj]

        sumEstSumAn2 = torch.sum(EstSumAn2).item()
        sumEstSumAiAj = torch.sum(EstSumAiAj).item()

        EstNoiseEnergy2 = 2.0 * noisePower * sumEstSumAn2 + 4.0 * noisePower * sumEstSumAiAj
        tau = math.sqrt(EstNoiseEnergy2 / 2.0)
        EstNoiseEnergy = tau * math.sqrt(math.pi / 2.0)
        EstNoiseEnergySigma = math.sqrt((2.0 - math.pi / 2.0) * tau * tau)

        T = EstNoiseEnergy + k * EstNoiseEnergySigma
        T = T / 1.7
        Energy = torch.maximum(Energy - T, zero)

        EnergyAll = EnergyAll + Energy
        AnAll = AnAll + sumAn_ThisOrient

    ResultPC = EnergyAll / (AnAll + 1e-12)
    return ResultPC


def FeatureSIM(
    imageRef: Union[np.ndarray, torch.Tensor],
    imageDis: Union[np.ndarray, torch.Tensor],
    device: Optional[torch.device] = None,
) -> Tuple[float, float]:
    """
    Compute FSIM and FSIMc between two images (MATLAB FSIM.m port).
    Supports grayscale (H x W) and color (H x W x 3). Values expected 0..255.
    Returns: (FSIM, FSIMc)
    """
    ref = _to_tensor(imageRef, device=device)
    dis = _to_tensor(imageDis, device=device)

    rows, cols = ref.shape[0], ref.shape[1]
    is_color = (ref.ndim == 3 and ref.shape[2] == 3)

    # Build YIQ for color or use grayscale directly
    if is_color:
        R1, G1, B1 = ref[..., 0], ref[..., 1], ref[..., 2]
        R2, G2, B2 = dis[..., 0], dis[..., 1], dis[..., 2]

        Y1 = 0.299 * R1 + 0.587 * G1 + 0.114 * B1
        Y2 = 0.299 * R2 + 0.587 * G2 + 0.114 * B2
        I1 = 0.596 * R1 - 0.274 * G1 - 0.322 * B1
        I2 = 0.596 * R2 - 0.274 * G2 - 0.322 * B2
        Q1 = 0.211 * R1 - 0.523 * G1 + 0.312 * B1
        Q2 = 0.211 * R2 - 0.523 * G2 + 0.312 * B2
    else:
        Y1 = ref
        Y2 = dis
        # For grayscale, FSIMc == FSIM. We still define I/Q to keep code uniform.
        I1 = torch.ones(rows, cols, device=ref.device)
        I2 = torch.ones(rows, cols, device=ref.device)
        Q1 = torch.ones(rows, cols, device=ref.device)
        Q2 = torch.ones(rows, cols, device=ref.device)

    # Automatic downsampling
    minDimension = min(rows, cols)
    Fd = max(1, int(round(minDimension / 256.0)))

    Y1 = _avg_downsample(Y1, Fd)
    Y2 = _avg_downsample(Y2, Fd)
    I1 = _avg_downsample(I1, Fd)
    I2 = _avg_downsample(I2, Fd)
    Q1 = _avg_downsample(Q1, Fd)
    Q2 = _avg_downsample(Q2, Fd)

    # Phase congruency
    PC1 = phasecong2(Y1)
    PC2 = phasecong2(Y2)

    # Gradient maps (Sobel-like kernels used in FSIM)
    dx = torch.tensor([[3, 0, -3], [10, 0, -10], [3, 0, -3]], dtype=Y1.dtype, device=Y1.device) / 16.0
    dy = torch.tensor([[3, 10, 3], [0, 0, 0], [-3, -10, -3]], dtype=Y1.dtype, device=Y1.device) / 16.0

    IxY1 = _conv2_same(Y1, dx)
    IyY1 = _conv2_same(Y1, dy)
    gradientMap1 = torch.sqrt(IxY1 ** 2 + IyY1 ** 2)

    IxY2 = _conv2_same(Y2, dx)
    IyY2 = _conv2_same(Y2, dy)
    gradientMap2 = torch.sqrt(IxY2 ** 2 + IyY2 ** 2)

    # FSIM (luminance only)
    T1 = 0.85
    T2 = 160.0
    PCSimMatrix = (2.0 * PC1 * PC2 + T1) / (PC1 ** 2 + PC2 ** 2 + T1)
    gradientSimMatrix = (2.0 * gradientMap1 * gradientMap2 + T2) / (gradientMap1 ** 2 + gradientMap2 ** 2 + T2)
    PCm = torch.maximum(PC1, PC2)
    SimMatrix = gradientSimMatrix * PCSimMatrix * PCm
    denom = torch.sum(PCm)
    FSIM = (torch.sum(SimMatrix) / (denom + 1e-12)).item()

    # FSIMc (color)
    if is_color:
        T3 = 200.0
        T4 = 200.0
        ISimMatrix = (2.0 * I1 * I2 + T3) / (I1 ** 2 + I2 ** 2 + T3)
        QSimMatrix = (2.0 * Q1 * Q2 + T4) / (Q1 ** 2 + Q2 ** 2 + T4)

        lam = 0.03
        colorSim = _real_pow_lam(ISimMatrix * QSimMatrix, lam)
        SimMatrixC = gradientSimMatrix * PCSimMatrix * colorSim * PCm
        FSIMc = (torch.sum(SimMatrixC) / (denom + 1e-12)).item()
    else:
        FSIMc = FSIM

    return FSIM, FSIMc


if __name__ == "__main__":
    # Example usage:
    # Load two images via numpy (H x W x 3), in range [0, 255]
    # img1 = np.asarray(...)  # e.g., using imageio.imread
    # img2 = np.asarray(...)
    # fsim, fsimc = FeatureSIM(img1, img2)
    # print("FSIM:", fsim, "FSIMc:", fsimc)
    pass
    print("1")

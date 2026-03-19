from dataset_holo import *
from util import *
import torch
import torch.nn as nn
import wandb
import tqdm
import argparse
import sys

from holo2lf import holo2lf, lf2holo
from lightfield.preprocess_pytorch import DF_LightFieldDataset_preload, DF_LightFieldDataset, \
    OLASLightFieldDataset_preload

sys.path.append('../../../')
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure as msssim
from models.networks import LFRenderHolo
import torch.optim as optim
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, ConcatDataset
from loss_holo import *
import datetime
import json

def tv_loss(x):
    """
    Computes the Total Variation (TV) loss for a single data tensor.
    
    This function calculates the total variation of a tensor, which measures
    the smoothness or roughness of the image.

    Args:
        data (torch.Tensor): Input tensor in NCHW format (N, C, H, W)   

    Returns:
        torch.Tensor: The total variation loss for the input tensor 
    """
    """Compute total variation for a single tensor"""
    # Horizontal gradient: difference between adjacent pixels along width
    h_grad = x[:, :, :, 1:] - x[:, :, :, :-1]
    
    # Vertical gradient: difference between adjacent pixels along height  
    v_grad = x[:, :, 1:, :] - x[:, :, :-1, :]
    
    # Compute TV as sum of L1 norms of gradients
    tv_h = torch.mean(torch.abs(h_grad))
    tv_v = torch.mean(torch.abs(v_grad))
        
    return tv_h + tv_v

def frequency_regularization_loss(x, suppress_high_freq=True):
    """
    Frequency domain regularization to suppress periodic artifacts.
    
    Args:
        x (torch.Tensor): Input tensor in NCHW format
        suppress_high_freq (bool): Whether to suppress high frequencies
    
    Returns:
        torch.Tensor: Frequency regularization loss
    """
    # Apply 2D FFT
    x_fft = torch.fft.fft2(x)
    x_fft_shifted = torch.fft.fftshift(x_fft)
    
    # Get magnitude spectrum
    magnitude = torch.abs(x_fft_shifted)
    
    # Create frequency mask to suppress periodic patterns
    H, W = x.shape[-2:]
    center_h, center_w = H // 2, W // 2
    
    # Create coordinate grids
    y, x_coord = torch.meshgrid(torch.arange(H, device=x.device), 
                                torch.arange(W, device=x.device), indexing='ij')
    
    # Distance from center
    dist = torch.sqrt((y - center_h)**2 + (x_coord - center_w)**2)
    
    if suppress_high_freq:
        # Penalize high frequencies more (which often contain periodic artifacts)
        freq_weight = (dist / (min(H, W) / 2)).clamp(0, 1)
        loss = torch.mean(magnitude * freq_weight)
    else:
        # Penalize specific frequency bands where periodic patterns occur
        # Target frequencies that are likely to cause periodic artifacts
        periodic_freq_mask = ((dist > min(H, W) / 8) & (dist < min(H, W) / 4)).float()
        loss = torch.mean(magnitude * periodic_freq_mask)
    
    return loss

def phase_smoothness_loss(hologram):
    """
    Encourage smooth phase transitions in the hologram to reduce artifacts.
    
    Args:
        hologram (torch.Tensor): Complex hologram tensor
    
    Returns:
        torch.Tensor: Phase smoothness loss
    """
    if torch.is_complex(hologram):
        phase = torch.angle(hologram)
    else:
        # If hologram is real (phase-only), treat it as phase directly
        phase = hologram
    
    # Compute phase gradients
    phase_grad_h = phase[:, :, :, 1:] - phase[:, :, :, :-1]
    phase_grad_v = phase[:, :, 1:, :] - phase[:, :, :-1, :]
    
    # Handle phase wrapping by using circular distance
    phase_grad_h = torch.atan2(torch.sin(phase_grad_h), torch.cos(phase_grad_h))
    phase_grad_v = torch.atan2(torch.sin(phase_grad_v), torch.cos(phase_grad_v))
    
    # L2 norm of phase gradients
    smoothness_loss = torch.mean(phase_grad_h**2) + torch.mean(phase_grad_v**2)
    
    return smoothness_loss

def ssim_loss(pred, target, data_range=1.0, size_average=True):
    """
    Compute SSIM loss between prediction and target.
    
    Args:
        pred (torch.Tensor): Predicted images in NCHW format
        target (torch.Tensor): Target images in NCHW format
        data_range (float): Value range of input images (usually 1.0 or 255)
        size_average (bool): Whether to average the loss
    
    Returns:
        torch.Tensor: SSIM loss (1 - SSIM)
    """
    # Ensure inputs are in the right format
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)
    
    # Calculate SSIM using a sliding window approach
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    
    mu1 = torch.nn.functional.avg_pool2d(pred, 3, 1, 1)
    mu2 = torch.nn.functional.avg_pool2d(target, 3, 1, 1)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = torch.nn.functional.avg_pool2d(pred * pred, 3, 1, 1) - mu1_sq
    sigma2_sq = torch.nn.functional.avg_pool2d(target * target, 3, 1, 1) - mu2_sq
    sigma12 = torch.nn.functional.avg_pool2d(pred * target, 3, 1, 1) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    if size_average:
        return 1 - ssim_map.mean()
    else:
        return 1 - ssim_map.mean(1).mean(1).mean(1)

def save_performance_json(summary_dict, per_seed_list, save_dir="../results/lf", file_name=None):
    os.makedirs(save_dir, exist_ok=True)
    if file_name is None:
        file_name = f"{net_name}_{dataset_type}_test_metrics.json"

    output_path = os.path.join(save_dir, file_name)
    payload = {
        "timestamp": datetime.datetime.now().isoformat(),
        "net_name": net_name,
        "dataset_type": dataset_type,
        "image_resolution": {"H_test": int(H_test), "W_test": int(W_test)},
        "num_input_views": int(numInputViews),
        "num_total_views_yx": [int(numTotalViewsYX[0]), int(numTotalViewsYX[1])],
        "num_sup_views_yx": [int(numSupViewsYX[0]), int(numSupViewsYX[1])],
        "test_range": {"start": int(startSceneIDXTest), "end": int(endSceneIDXTest)},
        "summary": {
            "loss_mean": float(summary_dict["loss_mean"]),
            "psnr_mean": float(summary_dict["psnr_mean"]),
            "ssim_mean": float(summary_dict["ssim_mean"]),
        },
        "per_seed": per_seed_list,
    }
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Metrics saved to {output_path}")

def create_circular_weight_mask(height, width, center_weight=1.0, edge_weight=0.1, falloff_type='gaussian', device='cpu'):
    """
    Create a circular weight mask for foveal emphasis.
    
    Args:
        height (int): Height of the mask
        width (int): Width of the mask
        center_weight (float): Weight at the center (fovea)
        edge_weight (float): Weight at the edges
        falloff_type (str): Type of falloff ('gaussian', 'linear', 'quadratic')
        device (str): Device to create the mask on
    
    Returns:
        torch.Tensor: Circular weight mask of shape (1, 1, height, width)
    """
    # Create coordinate grids
    y, x = torch.meshgrid(torch.arange(height, device=device), 
                         torch.arange(width, device=device), indexing='ij')
    
    # Center coordinates
    center_y, center_x = height // 2, width // 2
    
    # Distance from center (normalized to [0, 1])
    max_dist = torch.sqrt(torch.tensor((center_y**2 + center_x**2), dtype=torch.float32))
    dist = torch.sqrt((y - center_y)**2 + (x - center_x)**2) / max_dist
    
    # Apply different falloff types
    if falloff_type == 'gaussian':
        # Gaussian falloff
        sigma = 0.3  # Controls the spread of the Gaussian
        weights = center_weight * torch.exp(-(dist**2) / (2 * sigma**2))
        weights = torch.clamp(weights, min=edge_weight)
    elif falloff_type == 'linear':
        # Linear falloff
        weights = center_weight - (center_weight - edge_weight) * dist
    elif falloff_type == 'quadratic':
        # Quadratic falloff
        weights = center_weight - (center_weight - edge_weight) * (dist**2)
    else:
        raise ValueError(f"Unknown falloff_type: {falloff_type}")
    
    # Reshape to (1, 1, H, W) for broadcasting
    return weights.unsqueeze(0).unsqueeze(0)

def foveal_weighted_loss(pred, target, loss_fn, weight_mask):
    """
    Apply foveal weighting to any element-wise loss function.
    
    Args:
        pred (torch.Tensor): Predicted tensor
        target (torch.Tensor): Target tensor
        loss_fn (callable): Loss function that takes (pred, target) and returns element-wise loss
        weight_mask (torch.Tensor): Weight mask for foveal emphasis
    
    Returns:
        torch.Tensor: Weighted loss
    """
    # Compute element-wise loss
    if loss_fn == torch.nn.functional.mse_loss:
        element_loss = (pred - target) ** 2
    elif loss_fn == torch.nn.functional.l1_loss:
        element_loss = torch.abs(pred - target)
    else:
        # For other loss functions, compute element-wise manually
        element_loss = (pred - target) ** 2  # Default to MSE
    
    # Apply weights and compute mean
    weighted_loss = element_loss * weight_mask
    return torch.mean(weighted_loss)

# Module-level function addition (placed below save_lightfield)
def save_lightfield(lf, lf_target, seed_idx, psnr_value, ssim_value, numSupViewsYX=(3, 3)):
    total, C, H, W = lf.shape
    row_num, column_num = numSupViewsYX[0], numSupViewsYX[1]
    N = total//row_num*column_num

    for i in range(row_num):
        for j in range(column_num):
            save_dir = f"../results/lf/seed{seed_idx:04d}"
            os.makedirs(save_dir, exist_ok=True)
            if C == 3:
                cv2.imwrite(f"{save_dir}/rec_{i}_{j}_({psnr_value[i*row_num+j]:.2f}_{ssim_value[i*row_num+j]:.4f}).png",
                            lf[i*row_num+j].permute(1, 2, 0).detach().cpu().numpy()[..., ::-1]*255)
                cv2.imwrite(f"{save_dir}/tar_{i}_{j}.png",
                            lf_target[i*row_num+j].permute(1, 2, 0).detach().cpu().numpy()[..., ::-1]*255)
            else:
                cv2.imwrite(f"{save_dir}/rec_{i}_{j}_({psnr_value[i*row_num+j]:.2f}_{ssim_value[i*row_num+j]:.4f}).png",
                            lf[i*row_num+j].permute(1, 2, 0).detach().cpu().numpy()*255)
                cv2.imwrite(f"{save_dir}/tar_{i}_{j}.png",
                            lf_target[i*row_num+j].permute(1, 2, 0).detach().cpu().numpy()*255)
    # # Write video from (0, 0) to (row_num-1, column-1)
    # name_video_rec = name_rec_tmp.replace("(i, j)_recon.png", "recon.mp4")
    # name_video_tar = name_tar_tmp.replace("(i, j)_target.png", "target.mp4")
    # path_video_rec = f"{dir_rgb}/{name_video_rec}"
    # path_video_tar = f"{dir_rgb}/{name_video_tar}"
    # imageio.mimsave(path_video_rec, rec_list, fps=24)
    # imageio.mimsave(path_video_tar, tar_list, fps=24)
    #
    # # Write circular viewing demo (orbit around grid center)
    # circ_idx = generate_circular_indices(row_num, column_num, num_frames=180, radius=None)
    # rec_list_circ = [rec_list[i * column_num + j] for (i, j) in circ_idx]
    # tar_list_circ = [tar_list[i * column_num + j] for (i, j) in circ_idx]
    # name_video_rec_circ = name_rec_tmp.replace("(i, j)_recon.png", "recon_circular.mp4")
    # name_video_tar_circ = name_tar_tmp.replace("(i, j)_target.png", "target_circular.mp4")
    # path_video_rec_circ = f"{dir_rgb}/{name_video_rec_circ}"
    # path_video_tar_circ = f"{dir_rgb}/{name_video_tar_circ}"
    # imageio.mimsave(path_video_rec_circ, rec_list_circ, fps=24)
    # imageio.mimsave(path_video_tar_circ, tar_list_circ, fps=24)
    #
    # # Spherical-style viewing (concentric rings sweeping azimuth)
    # sph_idx = generate_spherical_indices(row_num, column_num, num_rings=6, frames_per_ring=60, inward=False,
    #                                      center_hold=12)
    # rec_list_sph = [rec_list[i * column_num + j] for (i, j) in sph_idx]
    # tar_list_sph = [tar_list[i * column_num + j] for (i, j) in sph_idx]
    # name_video_rec_sph = name_rec_tmp.replace("(i, j)_recon.png", "recon_spherical.mp4")
    # name_video_tar_sph = name_tar_tmp.replace("(i, j)_target.png", "target_spherical.mp4")
    # path_video_rec_sph = f"{dir_rgb}/{name_video_rec_sph}"
    # path_video_tar_sph = f"{dir_rgb}/{name_video_tar_sph}"
    # imageio.mimsave(path_video_rec_sph, rec_list_sph, fps=24)
    # imageio.mimsave(path_video_tar_sph, tar_list_sph, fps=24)

def test_model(model_r, model_g, model_b, test_loader, criterion, numSupViewsYX):
    model_r.eval()
    model_g.eval()
    model_b.eval()
    model_r.propagator.slm_resolution_setter((H_test, W_test))
    model_g.propagator.slm_resolution_setter((H_test, W_test))
    model_b.propagator.slm_resolution_setter((H_test, W_test))
    accumulate_test_loss = 0.0
    accumulate_test_psnr, accumulate_test_ssim = 0, 0
    per_seed_metrics = []
    with torch.no_grad():
        t_test = tqdm.tqdm(test_loader)
        t_test.set_description(f"Test")
        for i, (inputs, batch_y, seed_idx) in enumerate(t_test):
            inputs_r = inputs[:, :, (0, 3)]
            inputs_g = inputs[:, :, (1, 3)]
            inputs_b = inputs[:, :, (2, 3)]
            batch_y_r = batch_y[:, :, 0, None]
            batch_y_g = batch_y[:, :, 1, None]
            batch_y_b = batch_y[:, :, 2, None]
            seed_idx = seed_idx[0].item()

            inputs_r = torch.cat([inputs_r[:, :, 0], inputs_r[:, :, 1]], dim=1)
            inputs_g = torch.cat([inputs_g[:, :, 0], inputs_g[:, :, 1]], dim=1)
            inputs_b = torch.cat([inputs_b[:, :, 0], inputs_b[:, :, 1]], dim=1)
            inputs_r = inputs_r.to(device)  # N 9*2 HW
            inputs_g = inputs_g.to(device)  # N 9*2 HW
            inputs_b = inputs_b.to(device)  # N 9*2 HW
            batch_y_r = batch_y_r.to(device)
            batch_y_g = batch_y_g.to(device)
            batch_y_b = batch_y_b.to(device)

            outputs_r, dense_lf_r = model_r(inputs_r)  # N1HW, N1HWUV
            outputs_g, dense_lf_g = model_g(inputs_g)  # N1HW, N1HWUV
            outputs_b, dense_lf_b = model_b(inputs_b)  # N1HW, N1HWUV

            rec_r = model_r.holo2lf_poh(outputs_r) # N numOutputViews 1HW
            rec_g = model_g.holo2lf_poh(outputs_g)
            rec_b = model_b.holo2lf_poh(outputs_b)
            rec_r = torch.cat([rec_r[n] for n in range(rec_r.shape[0])], dim=0) # N*numOutputViews 1HW
            rec_g = torch.cat([rec_g[n] for n in range(rec_g.shape[0])], dim=0) # N*numOutputViews 1HW
            rec_b = torch.cat([rec_b[n] for n in range(rec_b.shape[0])], dim=0) # N*numOutputViews 1HW
            batch_y_r = torch.cat([batch_y_r[n] for n in range(batch_y_r.shape[0])], dim=0)
            batch_y_g = torch.cat([batch_y_g[n] for n in range(batch_y_g.shape[0])], dim=0)
            batch_y_b = torch.cat([batch_y_b[n] for n in range(batch_y_b.shape[0])], dim=0)

            rec = torch.cat([rec_r, rec_g, rec_b], dim=1)
            batch_y = torch.cat([batch_y_r, batch_y_g, batch_y_b], dim=1)

            rec = crop(rec, "nchw", (512, 512))
            batch_y = crop(batch_y, "nchw", (512, 512))

            with torch.no_grad():
                s = (rec * batch_y).mean(dim=(-1, -2), keepdims=True) / (rec ** 2).mean(
                    dim=(-1, -2), keepdims=True)  # scale minimizing MSE btw recon and target
            rec = rec * s

            psnr_value = psnr_tensor(batch_y, rec, reduction=None)
            ssim_value = ssim_tensor(batch_y, rec, reduction="none")

            loss = 0
            loss_l2 = criterion(rec, batch_y)
            # loss_tv = tv_loss(rec)
            loss += loss_l2
            # loss += loss_tv
            accumulate_test_loss += loss.item()
            accumulate_test_psnr += torch.mean(psnr_value)
            accumulate_test_ssim += torch.mean(ssim_value)

            per_seed_metrics.append({
                "seed_idx": int(seed_idx),
                "loss": float(loss.item()),
                "psnr_mean": float(torch.mean(psnr_value).item()),
                "ssim_mean": float(torch.mean(ssim_value).item())
            })

            save_lightfield(rec, batch_y, seed_idx, psnr_value, ssim_value, (numSupViewsYX[0], numSupViewsYX[1]))
            # cv2.imwrite("../tmp/tmp1.png", inputs[0, 0].detach().cpu().numpy() * 255)
            # cv2.imwrite("../tmp/tmp2.png", inputs[0, 9].detach().cpu().numpy() * 255)
            # # cv2.imwrite("../tmp/tmp4.png", torch.abs(dense_lf[0, 0, :, :, 4, 4]).detach().cpu().numpy() * 255)
            # # cv2.imwrite("tmp4.png", torch.abs(dense_lf[41, 0]).detach().cpu().numpy()*255)
            # # cv2.imwrite("tmp5.png", torch.abs(dense_lf_consistency[0, 0, :, :, 4, 4]).detach().cpu().numpy()*255)
            # cv2.imwrite("../tmp/tmp6.png", (outputs[0, 0] % (2 * torch.pi) / (2 * torch.pi)).detach().cpu().numpy() * 255)

        epoch_test_loss = accumulate_test_loss / len(test_loader)
        epoch_test_psnr = accumulate_test_psnr / len(test_loader)
        epoch_test_ssim = accumulate_test_ssim / len(test_loader)
        print('Test Loss: {:.4f} PSNR: {:.4f} SSIM: {:.4f}\n'.format( epoch_test_loss, epoch_test_psnr, epoch_test_ssim))

        summary = {
            "loss_mean": float(epoch_test_loss),
            "psnr_mean": float(epoch_test_psnr),
            "ssim_mean": float(epoch_test_ssim)
        }
        save_performance_json(summary, per_seed_metrics)

if __name__ == '__main__':
    # ============================================================================
    # COMMAND LINE ARGUMENTS
    # ============================================================================
    parser = argparse.ArgumentParser(description="Light Field Holography Training Script")
    parser.add_argument("--dataset_type", type=str, default="DFDataset",
                        choices=["DFDataset", "LFDD", "LFDS"],
                       help="Specify the dataset in DFDataset, LFDD, LFDS.")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Device to use.")
    args = parser.parse_args()

    # ============================================================================
    # DEVICE AND ENVIRONMENT SETUP
    # ============================================================================
    seed_torch()
    os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1'
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # ============================================================================
    # DATASET AND SCENE CONFIGURATION
    # ============================================================================
    DF_DATA_PATH = '../data_lightfield'
    LFDD_data_path = "../LFDD"
    LFDS_data_path = "../LFDS"
    OLAS_test_data_path = "../lightfield-test_small"
    LFDD_test_data_path = "../lightfield-test_small_LFDD"
    LFDS_test_data_path = "../lightfield-test_small_LFDS"
    dataset_type = args.dataset_type

    # Scene indices for training and testing
    startSceneIDXTest, endSceneIDXTest = 65, 84
    validSceneIdxListTest = np.arange(startSceneIDXTest, endSceneIDXTest + 1)
    
    # Light field configuration
    numInputViews = 9
    numTotalViewsYX = [9, 9]
    numSupViewsYX = [1, 3]
    numTotalViews = numTotalViewsYX[0] * numTotalViewsYX[1]
    numSupViews = numSupViewsYX[0] * numSupViewsYX[1]
    HalfViewY, HalfViewX = (numTotalViewsYX[0] - 1) // 2, (numTotalViewsYX[1] - 1) // 2

    # ============================================================================
    # VIEW SELECTION CONFIGURATION
    # ============================================================================
    if numInputViews == 9:
        sparseView33_list = [
            0, HalfViewX, numTotalViewsYX[1] - 1,
            HalfViewY * numTotalViewsYX[1], (numTotalViews - 1) // 2, HalfViewY * numTotalViewsYX[1] + numTotalViewsYX[1] - 1,
            (numTotalViewsYX[0] - 1) * numTotalViewsYX[1], (numTotalViewsYX[0] - 1) * numTotalViewsYX[1] + HalfViewX,
            numTotalViews - 1
        ]
        # sparseView33_list = [30, 31, 32,
        #                      39, 40, 41,
        #                      48, 49, 50]

        if numSupViewsYX[1] == 5:
            supervisionView_list = [
                0, 2, 4, 6, 8,
                18, 20, 22, 24, 26,
                36, 38, 40, 42, 44,
                54, 56, 58, 60, 62,
                72, 74, 76, 78, 80
            ]
        elif numSupViewsYX[1] == 3:
            # supervisionView_list = sparseView33_list
            if dataset_type == "DFDataset":
                supervisionView_list =  [39, 40, 41,]
            elif dataset_type == "LFDD":
                supervisionView_list = [36, 40, 44, ]
        elif numSupViewsYX[1] == 9:
            supervisionView_list = [i for i in range(81)]
        elif numSupViewsYX[1] == 1:
            supervisionView_list = [40]
    elif numInputViews == 5:
        sparseView33_list = [
            0, numTotalViewsYX[1] - 1, (numTotalViews - 1) // 2, 
            (numTotalViewsYX[0] - 1) * numTotalViewsYX[1], numTotalViews - 1
        ]
        supervisionView_list = [
            0, HalfViewX, numTotalViewsYX[1] - 1,
            HalfViewY * numTotalViewsYX[1], (numTotalViews - 1) // 2, HalfViewY * numTotalViewsYX[1] + numTotalViewsYX[1] - 1,
            (numTotalViewsYX[0] - 1) * numTotalViewsYX[1], (numTotalViewsYX[0] - 1) * numTotalViewsYX[1] + HalfViewX,
            numTotalViews - 1
        ]
    else:
        raise ValueError("You need to define the input view list")

    # Novel view lists
    novelView_deepfocus_list = [view for view in range(numTotalViews) if view not in sparseView33_list]
    novelView_list = [view for view in supervisionView_list if view not in sparseView33_list]

    # ============================================================================
    # TRAINING HYPERPARAMETERS
    # ============================================================================
    BATCH_SIZE = 1
    INTERLEAVE_RATE = 1
    depth_mid = 0.20

    # ============================================================================
    # IMAGE RESOLUTION CONFIGURATION
    # ============================================================================
    # Original image sizes
    H_org_train, W_org_train = 512, 512
    H_org_test, W_org_test = 512, 512
    
    # Processing image sizes
    H_train, W_train = 1024, 1024
    H_test, W_test = 1024, 1024

    # ============================================================================
    # COLOR AND OPTICAL PARAMETERS
    # ============================================================================
    # Wavelengths for RGB channels (in meters)
    WAVE_LENGTH_COLOR_R = 638 * 1e-9
    WAVE_LENGTH_COLOR_G = 520 * 1e-9
    WAVE_LENGTH_COLOR_B = 450 * 1e-9
    pixel_pitch = 6.4 * 1e-6

    # Wavelength array setup
    wavelength_r = np.array([[[WAVE_LENGTH_COLOR_R]]])
    wavelength_g = np.array([[[WAVE_LENGTH_COLOR_G,]]])
    wavelength_b = np.array([[[WAVE_LENGTH_COLOR_B]]])


    # Dataset parameters
    full_color_train = True
    full_color_test = True
    depthScale = 12.0
    diopterScale = 2.2

    # ============================================================================
    # MODEL AND CHECKPOINT CONFIGURATION
    # ============================================================================
    net_name = "UNet+SingleColor_wo_EC"
    # Alternative network options:
    # net_name = "YNet+SingleColor_wo_EC_inte(2)"
    # net_name = "YNet+SingleColor_wo_EC_inte(4)"

    # checkpoint_dir_r = f"../checkpoint/lf/{net_name}_{dataset_type}_inputPreView/r"
    # checkpoint_dir_g = f"../checkpoint/lf/{net_name}_{dataset_type}_inputPreView/g"
    # checkpoint_dir_b = f"../checkpoint/lf/{net_name}_{dataset_type}_inputPreView/b"
    checkpoint_dir_r = f"../checkpoint/lf/{net_name}_{dataset_type}_inputTarView/r"
    checkpoint_dir_g = f"../checkpoint/lf/{net_name}_{dataset_type}_inputTarView/g"
    checkpoint_dir_b = f"../checkpoint/lf/{net_name}_{dataset_type}_inputTarView/b"
    checkpoint_deepfocus_dir = f"../lightfield/saved_models-llf4d-pytorch_{dataset_type}"
    
    # Create checkpoint directory if it doesn't exist
    if not os.path.exists(checkpoint_dir_r) or not os.path.exists(checkpoint_dir_g) or not os.path.exists(checkpoint_dir_b):
        raise FileNotFoundError(f"Checkpoint directory does not exist.")

    # ============================================================================
    # PROPAGATOR INITIALIZATION
    # ============================================================================
    propagator_r = Angular_Spectrum_Method(
        wave_length=wavelength_r,
        slm_resolution=(H_train, W_train),  # (row, column)
        pixel_pitch=pixel_pitch,
        gpu_id=device,
        linear_convolution=True
    )
    propagator_g = Angular_Spectrum_Method(
        wave_length=wavelength_g,
        slm_resolution=(H_train, W_train),  # (row, column)
        pixel_pitch=pixel_pitch,
        gpu_id=device,
        linear_convolution=True
    )
    propagator_b = Angular_Spectrum_Method(
        wave_length=wavelength_b,
        slm_resolution=(H_train, W_train),  # (row, column)
        pixel_pitch=pixel_pitch,
        gpu_id=device,
        linear_convolution=True
    )

    # ============================================================================
    # MODEL INITIALIZATION
    # ============================================================================
    input_dim = 2 * numInputViews
    output_dim = len(novelView_list)
    
    model_r = LFRenderHolo(
        propagator=propagator_r,
        sparseView_list=sparseView33_list,
        supervision_list=supervisionView_list,
        onvelView_deepfocus_list=novelView_deepfocus_list,
        n_fft=numSupViewsYX,
        hop_length=(1, 1),
        win_length=numSupViewsYX,
        numInputViews=numInputViews,
        numTotalXview=numTotalViewsYX[1],
        numTotalYview=numTotalViewsYX[0],
        depth=depth_mid,
        net_name=net_name,
        color="r"
    ).to(device)
    model_g = LFRenderHolo(
        propagator=propagator_g,
        sparseView_list=sparseView33_list,
        supervision_list=supervisionView_list,
        onvelView_deepfocus_list=novelView_deepfocus_list,
        n_fft=numSupViewsYX,
        hop_length=(1, 1),
        win_length=numSupViewsYX,
        numInputViews=numInputViews,
        numTotalXview=numTotalViewsYX[1],
        numTotalYview=numTotalViewsYX[0],
        depth=depth_mid,
        net_name=net_name,
        color="g"
    ).to(device)
    model_b = LFRenderHolo(
        propagator=propagator_b,
        sparseView_list=sparseView33_list,
        supervision_list=supervisionView_list,
        onvelView_deepfocus_list=novelView_deepfocus_list,
        n_fft=numSupViewsYX,
        hop_length=(1, 1),
        win_length=numSupViewsYX,
        numInputViews=numInputViews,
        numTotalXview=numTotalViewsYX[1],
        numTotalYview=numTotalViewsYX[0],
        depth=depth_mid,
        net_name=net_name,
        color="b"
    ).to(device)
    
    # Load pre-trained deep focus model
    dict_r = torch.load(os.path.join(checkpoint_dir_r, f"model_inte({INTERLEAVE_RATE})_best.pth"), map_location=device, weights_only=False)
    dict_g = torch.load(os.path.join(checkpoint_dir_g, f"model_inte({INTERLEAVE_RATE})_best.pth"), map_location=device, weights_only=False)
    dict_b = torch.load(os.path.join(checkpoint_dir_b, f"model_inte({INTERLEAVE_RATE})_best.pth"), map_location=device, weights_only=False)
    model_r.load_state_dict(dict_r["model_state_dict"])
    model_g.load_state_dict(dict_g["model_state_dict"])
    model_b.load_state_dict(dict_b["model_state_dict"])
    if "inte" in net_name:
        model_r.loadandFreezeDeepFocus(
            os.path.join(checkpoint_deepfocus_dir, f'model_best_inte({INTERLEAVE_RATE}).pth'),
            map=device
        )
        model_g.loadandFreezeDeepFocus(
            os.path.join(checkpoint_deepfocus_dir, f'model_best_inte({INTERLEAVE_RATE}).pth'),
            map=device
        )
        model_b.loadandFreezeDeepFocus(
            os.path.join(checkpoint_deepfocus_dir, f'model_best_inte({INTERLEAVE_RATE}).pth'),
            map=device
        )
    else:
        model_r.loadandFreezeDeepFocus(
            os.path.join(checkpoint_deepfocus_dir, 'model_best.pth'), 
            map=device
        )
        model_g.loadandFreezeDeepFocus(
            os.path.join(checkpoint_deepfocus_dir, 'model_best.pth'),
            map=device
        )
        model_b.loadandFreezeDeepFocus(
            os.path.join(checkpoint_deepfocus_dir, 'model_best.pth'),
            map=device
        )

    # ============================================================================
    # LOSS FUNCTION AND OPTIMIZER
    # ============================================================================
    criterion = nn.MSELoss()
    # Optional scheduler:
    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100], gamma=0.5)

    # ============================================================================
    # DATASET AND DATALOADER SETUP
    # ============================================================================
    if dataset_type == "DFDataset":
        DF_dataset_test = DF_LightFieldDataset_preload(
            DF_DATA_PATH, H_test, W_test, H_org_test, H_org_test, numTotalViewsYX,
            validSceneIdxListTest, 3, depthScale, diopterScale,
            sparseView33_list, device, full_color_test,
            supervisionView_list, return_seed=True, transform=False
        )
        DF_OLAS_test_dataset = ConcatDataset([DF_dataset_test])
    elif dataset_type == "LFDD":
        LFDD_test_dataset = OLASLightFieldDataset_preload(LFDD_test_data_path, sparseView33_list,
                                                          supervisionView_list, H_test, W_test, fullColor=full_color_test,
                                                          ROIViewsYX=numTotalViewsYX, return_scene=True, transform=False)
        DF_OLAS_test_dataset = ConcatDataset([LFDD_test_dataset])

    elif dataset_type == "LFDS":
        LFDS_test_dataset = OLASLightFieldDataset_preload(LFDS_test_data_path, sparseView33_list,
                                                          supervisionView_list, H_test, W_test, fullColor=full_color_test,
                                                          ROIViewsYX=numTotalViewsYX, return_scene=True, transform=False)
        DF_OLAS_test_dataset = ConcatDataset([LFDS_test_dataset])
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    dataloaderTest = DataLoader(DF_OLAS_test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ============================================================================
    # START TRAINING
    # ============================================================================
    print(f"Starting testing...")
    print(f"Checkpoints read from: {checkpoint_dir_r.replace('/r', '')}")
    test_model(model_r, model_g, model_b, dataloaderTest, criterion, numSupViewsYX)



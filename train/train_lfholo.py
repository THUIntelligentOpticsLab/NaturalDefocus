import torch.optim as optim
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from loss_holo import *
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torch.utils.data import ConcatDataset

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
    

def calImageGradients(images):
    # x is a 4-D tensor NCHW
    dx = images[..., :, 1:] - images[..., :, :-1]
    dy = images[..., 1:, :] - images[..., :-1, :]
    return dx, dy

def grad_loss(data1, data2, criterion):
    dx1, dy1 = calImageGradients(data1)
    dx2, dy2 = calImageGradients(data2)
    return criterion(dx1, dx2) + criterion(dy1, dy2)

from dataset_holo import *
from util import *
import torch
import torch.nn as nn
import wandb
import tqdm
import argparse
import sys

from varifocal.code.holo2lf import holo2lf, lf2holo
from varifocal.code.lightfield.preprocess_pytorch import DF_LightFieldDataset_preload, DF_LightFieldDataset, \
    OLASLightFieldDataset_preload

sys.path.append('../../../')
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure as msssim
from varifocal.code.models.networks import LFRenderHolo

def parallax_weight(x, mid):
    sub_list = [torch.abs(x[i, None]-x[mid, None]) for i in range(x.shape[0])]
    sub_total =  torch.stack(sub_list, dim=0).sum(dim=0)
    cv2.imwrite("tmp.png", (sub_total/torch.max(sub_total))[0,0].detach().cpu().numpy()*255)
    return sub_total/torch.max(sub_total)

def save_lightfield(lf, lf_target, numSupViewsYX=(3, 3)):
    total, C, H, W = lf.shape
    color_list = ["blue", "green", "red"]
    row_num, column_num = numSupViewsYX[0], numSupViewsYX[1]
    N = total//row_num*column_num

    for i in range(row_num):
        for j in range(column_num):
            cv2.imwrite(f"../tmp/rec_{i}_{j}.png", lf[i*row_num+j].permute(1, 2, 0).detach().cpu().numpy()*255)
            cv2.imwrite(f"../tmp/tar_{i}_{j}.png", lf_target[i*row_num+j].permute(1, 2, 0).detach().cpu().numpy()*255)

def train_model(model, train_loader, test_loader, criterion, optimizer,
                supervisionView_list, numSupViewsYX, channel, num_epochs=25,
                checkpoint_dir="../checkpoint/lf"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    test_best_psnr = 0.
    # lpips = LearnedPerceptualImagePatchSimilarity(net_type='squeeze').to(device)

    for epoch in range(num_epochs):
        # Train
        model.train()
        model.DeepFocus.eval()
        model.propagator.slm_resolution_setter((H_train, W_train))
        accumulate_train_loss = 0.0
        t_train = tqdm.tqdm(train_loader)
        t_train.set_description(f"Train Epoch {epoch+1}/{num_epochs}")
        for inputs, batch_y in t_train:
            inputs = inputs[:, :, (channel, 3)]
            batch_y = batch_y[:, :, channel, None]
            # inputs = inputs.reshape(-1, input_dim, H_train, W_train)
            inputs = torch.cat([inputs[:, :, 0], inputs[:, :, 1]], dim=1)
            inputs = inputs.to(device)  # N 9*2 HW
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            outputs, dense_lf = model(inputs)  # N1HW, N1HWUV
            rec = model.holo2lf_poh(outputs)  # N numOutputViews 1HW
            # rec, batch_y = rec[:, :, 0].reshape(-1, 1, H_test, W_test), batch_y.reshape(-1, 1, H_test, W_test)
            rec, batch_y = torch.cat([rec[n] for n in range(rec.shape[0])], dim=0), torch.cat([batch_y[n] for n in range(batch_y.shape[0])], dim=0)
            # dense_lf_consistency = holo2lf(my_lf2holo(dense_lf, (numSupViewsYX[0], numSupViewsYX[1]), (1, 1)), (numSupViewsYX[0], numSupViewsYX[1]), (1, 1))

            rec = crop(rec, "nchw", (512, 512))
            batch_y = crop(batch_y, "nchw", (512, 512))

            with torch.no_grad():
                s = (rec * batch_y).mean(dim=(-1, -2), keepdims=True) / (rec ** 2).mean(
                    dim=(-1, -2), keepdims=True)  # scale minimizing MSE btw recon and target
            rec = rec * s

            # rec_lf_list = []
            # for x in range(numViewsYX[1]):
            #     for y in range(numViewsYX[0]):
            #         rec_lf_list.append(dense_lf[..., x, y])
            # dense_lf = torch.stack(rec_lf_list, dim=1)
            # dense_lf = torch.cat([dense_lf[n] for n in range(dense_lf.shape[0])], dim=0)
            # parallax_weight = parallax(batch_y, numSupViewsYX[0]*numSupViewsYX[1]//2)

            loss = 0
            loss_l2 = criterion(rec, batch_y)

            # loss_parallax = torch.mean(parallax_w * (rec - batch_y) ** 2)
            # loss_ssim = ssim_loss(rec, batch_y)
            # loss_grad = grad_loss(rec, batch_y, criterion)
            # loss_lpips = lpips(rec.repeat(1, 3, 1, 1), batch_y.repeat(1, 3, 1, 1))
            # loss_cpx = criterion(torch.abs(dense_lf), batch_y)
            # loss_stft_consistency = criterion(torch.abs(dense_lf), torch.abs(dense_lf_consistency))
            # loss_tv = tv_loss(rec)
            # loss_freq = frequency_regularization_loss(rec, suppress_high_freq=False)  # Target periodic frequencies
            # loss_phase = phase_smoothness_loss(outputs)  # Smooth hologram phase

            loss += loss_l2
            # loss += loss_cpx
            # loss += loss_stft_consistency
            # loss += loss_tv * 0.01  # Increased weight to better suppress periodic patterns
            # loss += loss_ssim*0.1
            # loss += loss_grad
            # loss += loss_parallax * 10.0
            # loss += loss_freq * 0.1  # Frequency domain regularization
            # loss += loss_phase * 0.2  # Phase smoothness regularization
            # loss += loss_lpips * 0.01

            t_train.set_postfix(loss=loss.item())

            loss.backward()
            optimizer.step()
            # scheduler.step()

            accumulate_train_loss += loss.item()

        epoch_train_loss = accumulate_train_loss / len(train_loader)
        print('Epoch {}/{} train Loss: {:.4f}\n'.format(epoch + 1, num_epochs, epoch_train_loss))
        
        # Validate
        if (epoch+1) % 5 == 0:
            model.eval()
            model.propagator.slm_resolution_setter((H_test, W_test))
            accumulate_test_loss = 0.0
            accumulate_test_psnr, accumulate_test_ssim = 0, 0
            with torch.no_grad():
                t_test = tqdm.tqdm(test_loader)
                t_test.set_description(f"Test Epoch {epoch+1}/{num_epochs}")
                for i, (inputs, batch_y) in enumerate(t_test):
                    inputs = inputs[:, :, (channel, 3)]
                    batch_y = batch_y[:, :, channel, None]
                    inputs = torch.cat([inputs[:, :, 0], inputs[:, :, 1]], dim=1)
                    inputs = inputs.to(device)  # N 9*2 HW
                    batch_y = batch_y.to(device)

                    outputs, dense_lf = model(inputs)  # N1HW, N1HWUV

                    rec = model.holo2lf_poh(outputs)  # N*numOutputViews 1HW
                    rec = torch.cat([rec[n] for n in range(rec.shape[0])], dim=0)
                    batch_y = torch.cat([batch_y[n] for n in range(batch_y.shape[0])], dim=0)

                    rec = crop(rec, "nchw", (512, 512))
                    batch_y = crop(batch_y, "nchw", (512, 512))

                    with torch.no_grad():
                        s = (rec * batch_y).mean(dim=(-1, -2), keepdims=True) / (rec ** 2).mean(
                            dim=(-1, -2), keepdims=True)  # scale minimizing MSE btw recon and target
                    rec = rec * s

                    psnr_value = psnr_tensor(batch_y, rec)
                    ssim_value = ssim_tensor(batch_y, rec)

                    loss = 0
                    loss_l2 = criterion(rec, batch_y)
                    # loss_grad = grad_loss(rec, batch_y, criterion)
                    # loss_lpips = lpips(rec.repeat(1, 3, 1, 1), batch_y.repeat(1, 3, 1, 1))
                    # loss_ssim = ssim_loss(rec, batch_y)
                    # loss_tv = tv_loss(rec)
                    loss += loss_l2
                    # loss += loss_grad
                    # loss += loss_tv*0.01
                    # loss += loss_ssim*0.1
                    # loss += loss_lpips * 0.01

                    accumulate_test_loss += loss.item()
                    accumulate_test_psnr += psnr_value
                    accumulate_test_ssim += ssim_value

                    if i == 0:
                        for n in range(rec.shape[0]):
                            psnr_value = psnr_tensor(batch_y[n, None, ], rec[n, None, ])
                            ssim_value = ssim_tensor(batch_y[n, None, ], rec[n, None, ])
                            print(psnr_value)
                            print(ssim_value)

                        save_lightfield(rec, batch_y, (numSupViewsYX[0], numSupViewsYX[1]))
                        cv2.imwrite("../tmp/tmp1.png", inputs[0, 0].detach().cpu().numpy() * 255)
                        cv2.imwrite("../tmp/tmp2.png", inputs[0, 9].detach().cpu().numpy() * 255)
                        # cv2.imwrite("../tmp/tmp4.png", torch.abs(dense_lf[0, 0, :, :, 4, 4]).detach().cpu().numpy() * 255)
                        # cv2.imwrite("tmp4.png", torch.abs(dense_lf[41, 0]).detach().cpu().numpy()*255)
                        # cv2.imwrite("tmp5.png", torch.abs(dense_lf_consistency[0, 0, :, :, 4, 4]).detach().cpu().numpy()*255)
                        cv2.imwrite("../tmp/tmp6.png", (outputs[0, 0] % (2 * torch.pi) / (2 * torch.pi)).detach().cpu().numpy() * 255)

            epoch_test_loss = accumulate_test_loss / len(test_loader)
            epoch_test_psnr = accumulate_test_psnr / len(test_loader)
            epoch_test_ssim = accumulate_test_ssim / len(test_loader)
            print('Epoch {}/{} test Loss: {:.4f} PSNR: {:.4f} SSIM: {:.4f}\n'
            .format(epoch + 1, num_epochs, epoch_test_loss, epoch_test_psnr, epoch_test_ssim)) 

            if epoch_test_psnr > test_best_psnr:
                test_best_psnr = epoch_test_psnr
                best_path = os.path.join(checkpoint_dir, f'model_inte({INTERLEAVE_RATE})_best.pth')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }, best_path)
                print(f'Best model saved: {best_path}')

        # Save checkpoint every 50 epochs or at the final epoch
        if (epoch + 1) % 50 == 0 or epoch + 1 == num_epochs:
            checkpoint_path = os.path.join(checkpoint_dir, f'model_inte({INTERLEAVE_RATE})_epoch_{epoch + 1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, checkpoint_path)
            print(f'Checkpoint saved: {checkpoint_path}')
            
            # Also save as latest model
            latest_path = os.path.join(checkpoint_dir, f'model_inte({INTERLEAVE_RATE})_latest.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, latest_path)
            print(f'Latest model saved: {latest_path}')

if __name__ == '__main__':
    # ============================================================================
    # COMMAND LINE ARGUMENTS
    # ============================================================================
    parser = argparse.ArgumentParser(description="Light Field Holography Training Script")
    parser.add_argument("--color", type=str, default="r",
                       help="Specify the color (e.g., 'r', 'g', 'b', 'rgb').")
    parser.add_argument("--dataset_type", type=str, default="DFDataset",
                        choices=["DFDataset", "LFDD", "LFDS"],
                       help="Specify the dataset in DFDataset, LFDD, LFDS.")
    parser.add_argument("--device", type=str, default="cuda:1",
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
    startSceneIDXTrain, endSceneIDXTrain = 0, 64
    startSceneIDXTest, endSceneIDXTest = 65, 84
    validSceneIdxListTrain = np.arange(startSceneIDXTrain, endSceneIDXTrain + 1)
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

        # sparseView33_list = [20, 22, 24,
        #                      38, 40, 42,
        #                      54, 58, 60]
        # sparseView33_list = [20, 21, 22, 23, 24,
        #                      29, 30, 31, 32, 33,
        #                      38, 39, 40, 41, 42,
        #                      47, 48, 49, 50, 51,
        #                      56, 57, 58, 59, 60]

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
            # supervisionView_list =  [30, 31, 32,
            #                          39, 40, 41,
            #                          48, 49, 50]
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

    # Derived view lists
    novelView_deepfocus_list = [view for view in range(numTotalViews) if view not in sparseView33_list]

    # ============================================================================
    # TRAINING HYPERPARAMETERS
    # ============================================================================
    BATCH_SIZE = 1
    INTERLEAVE_RATE = 1
    learning_rate = 1e-4
    depth_mid = 0.2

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

    # Color processing setup
    color = args.color
    color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
    C = 1 if color.lower() in ["r", "g", "b"] else 3
    color_index = color_index_dic[color.lower()]

    # Wavelength array setup
    wavelength = np.array([[[WAVE_LENGTH_COLOR_R, WAVE_LENGTH_COLOR_G, WAVE_LENGTH_COLOR_B]]])
    if color_index in [0, 1, 2]:
        wavelength = wavelength[..., color_index, None]
    else:
        wavelength = wavelength[..., color_index]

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

    checkpoint_dir = f"../checkpoint/lf/{net_name}_{dataset_type}_inputTarView/{color}"
    checkpoint_deepfocus_dir = f"../lightfield/saved_models-llf4d-pytorch_{dataset_type}"

    # Create checkpoint directory if it doesn't exist
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    # ============================================================================
    # PROPAGATOR INITIALIZATION
    # ============================================================================
    propagator = Angular_Spectrum_Method(
        wave_length=wavelength,
        slm_resolution=(H_train, W_train),  # (row, column)
        pixel_pitch=pixel_pitch,
        gpu_id=device,
        linear_convolution=True
    )

    # ============================================================================
    # MODEL INITIALIZATION
    # ============================================================================
    input_dim = 2 * numInputViews

    model = LFRenderHolo(
        propagator=propagator,
        sparseView_list=sparseView33_list,
        supervision_list=supervisionView_list,
        onvelView_deepfocus_list=novelView_deepfocus_list,
        n_fft=(numSupViewsYX[0], numSupViewsYX[1]),
        hop_length=(1, 1),
        win_length=(numSupViewsYX[0], numSupViewsYX[1]),
        numInputViews=numInputViews,
        numTotalXview=numTotalViewsYX[1],
        numTotalYview=numTotalViewsYX[0],
        depth=depth_mid,
        net_name=net_name,
        color=color
    ).to(device)
    # model = torch.compile(model)

    # Load pre-trained deep focus model
    if "inte(2)" in net_name:
        model.loadandFreezeDeepFocus(
            os.path.join(checkpoint_deepfocus_dir, 'model_best_inte(2).pth'),
            map=device
        )
    elif "inte(4)" in net_name:
        model.loadandFreezeDeepFocus(
            os.path.join(checkpoint_deepfocus_dir, 'model_best_inte(4).pth'),
            map=device
        )
    else:
        model.loadandFreezeDeepFocus(
            os.path.join(checkpoint_deepfocus_dir, 'model_best.pth'),
            map=device
        )

    # ============================================================================
    # LOSS FUNCTION AND OPTIMIZER
    # ============================================================================
    criterion = nn.MSELoss()
    optimizer = optim.Adam([{'params': model.parameters(), 'lr': learning_rate}])
    # Optional scheduler:
    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100], gamma=0.5)

    # ============================================================================
    # DATASET AND DATALOADER SETUP
    # ============================================================================
    # Using preloaded dataset for better performance
    # data_path, H, W, imH, imW, numViewsYX, validSceneIdxList, numChannels, depthScale, diopterScale,
    # inputView_list, outputView_list, device, full_color, supervisionView_list, return_full_lf=False, return_seed=False
    # ["DFDataset", "LFDD", "LFDS"]
    if dataset_type == "DFDataset":
        DF_dataset_train = DF_LightFieldDataset_preload(
            DF_DATA_PATH, H_train, W_train, H_org_train, W_org_train, numTotalViewsYX,
            validSceneIdxListTrain, 3, depthScale, diopterScale,
            inputView_list=sparseView33_list,
            device=device, full_color=full_color_train,
            supervisionView_list=supervisionView_list, transform=False
        )
        DF_dataset_test = DF_LightFieldDataset_preload(
            DF_DATA_PATH, H_test, W_test, H_org_test, H_org_test, numTotalViewsYX,
            validSceneIdxListTest, 3, depthScale, diopterScale,
            sparseView33_list, device, full_color_test,
            supervisionView_list, transform=False
        )
        DF_OLAS_train_dataset = ConcatDataset([DF_dataset_train])
        DF_OLAS_test_dataset = ConcatDataset([DF_dataset_test])
    elif dataset_type == "LFDD":
        LFDD_train_dataset = OLASLightFieldDataset_preload(LFDD_data_path, sparseView33_list,
                                                           supervisionView_list, H_test, W_test,
                                                           ROIViewsYX=numTotalViewsYX, return_scene=False,
                                                           transform=True)
        LFDD_test_dataset = OLASLightFieldDataset_preload(LFDD_test_data_path, sparseView33_list,
                                                          supervisionView_list, H_test, W_test,
                                                          fullColor=full_color_test, ROIViewsYX=numTotalViewsYX,
                                                          return_scene=False, transform=False)
        DF_OLAS_train_dataset = ConcatDataset([LFDD_train_dataset])
        DF_OLAS_test_dataset = ConcatDataset([LFDD_test_dataset])

    elif dataset_type == "LFDS":
        LFDS_train_dataset = OLASLightFieldDataset_preload(LFDS_data_path, sparseView33_list,
                                                           supervisionView_list, H_test, W_test,
                                                           ROIViewsYX=numTotalViewsYX, return_scene=False,
                                                           transform=True)
        LFDS_test_dataset = OLASLightFieldDataset_preload(LFDS_test_data_path, sparseView33_list,
                                                          supervisionView_list, H_test, W_test,
                                                          fullColor=full_color_test, ROIViewsYX=numTotalViewsYX,
                                                          return_scene=False, transform=False)
        DF_OLAS_train_dataset = ConcatDataset([LFDS_train_dataset])
        DF_OLAS_test_dataset = ConcatDataset([LFDS_test_dataset])
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

    dataloaderTrain = DataLoader(DF_OLAS_train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    dataloaderTest = DataLoader(DF_OLAS_test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ============================================================================
    # START TRAINING
    # ============================================================================
    print(f"Starting training for {200} epochs...")
    print(f"Checkpoints will be saved to: {checkpoint_dir}")
    train_model(model, dataloaderTrain, dataloaderTest, criterion, optimizer, supervisionView_list, numSupViewsYX,
                color_index, num_epochs=150, checkpoint_dir=checkpoint_dir)

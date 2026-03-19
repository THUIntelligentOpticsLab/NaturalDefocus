import configargparse
import torch.optim as optim
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, ConcatDataset
from loss_holo import *
# import image_loader, params

from dataset_holo import *
from util import *
import torch
import torch.nn as nn
import wandb
import tqdm
import argparse
import sys
import datetime
import json
from holo2lf import holo2lf, lf2holo
from lightfield.preprocess_pytorch import DF_LightFieldDataset_preload, DF_LightFieldDataset, \
    OLASLightFieldDataset_preload

sys.path.append('../../../')
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure as msssim
from models.networks import LFRenderHolo

def preprocess_mtnh_data(target_amp, depth, inputView_list, supervisionView_list, target_size=(1024, 1024)):
    # Normalize depth in shape of [1, 1, H, W, U, V]
    depth = ((depth - torch.amin(depth, dim=(-1, -2), keepdim=True)) /
             (torch.amax(depth, dim=(-1, -2), keepdim=True) - torch.amin(depth, dim=(-1, -2), keepdim=True)))
    # cv2.imwrite("depth.png", depth[0, 0, ..., 0, 0].numpy()*255)

    # [1, 3, H, W, U, V], [1, 1, H, W, U, V]
    N, C, H, W, U, V = target_amp.shape
    inputs_list = []
    batch_y_list = []
    assert sorted(inputView_list) == inputView_list and sorted(supervisionView_list) == supervisionView_list
    for i in range(U):
        for j in range(V):
            if i*U+j in inputView_list:
                inputs_list.append(torch.cat([target_amp[..., i, j], depth[..., i, j],], dim=1))
            if i*U+j in supervisionView_list:
                batch_y_list.append(target_amp[..., i, j])

    inputs = torch.stack(inputs_list, dim=1)    # [1, 9, 4, H, W]
    batch_y = torch.stack(batch_y_list, dim=1)  # [1, 3, 3, H, W]

    inputs = resize_crop(inputs, target_size, data_format="CHW", position="C")
    batch_y = resize_crop(batch_y, target_size, data_format="CHW", position="C")
    return inputs, batch_y

def save_lightfield(lf, lf_target, seed_idx, psnr_value, ssim_value, numSupViewsYX=(3, 3)):
    total, C, H, W = lf.shape
    row_num, column_num = numSupViewsYX[0], numSupViewsYX[1]
    N = total//row_num*column_num

    for i in range(row_num):
        for j in range(column_num):
            save_dir = f"../results/lf_test/{seed_idx}"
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
    hologram_dir = f"../results/holograms/lf_test/{net_name}/"
    os.makedirs(hologram_dir, exist_ok=True)
    with torch.no_grad():
        t_test = tqdm.tqdm(test_loader)
        t_test.set_description(f"Test")
        for i, (inputs, batch_y, target_idx) in enumerate(t_test):
            # inputs, batch_y = preprocess_mtnh_data(target_amp, depth, sparseView33_list, supervisionView_list)
            inputs_r = inputs[:, :, (0, 3)] # [1, 9, 2, H, W]
            inputs_g = inputs[:, :, (1, 3)]
            inputs_b = inputs[:, :, (2, 3)]
            batch_y_r = batch_y[:, :, 0, None]
            batch_y_g = batch_y[:, :, 1, None]
            batch_y_b = batch_y[:, :, 2, None]
            seed_idx = target_idx[0]
            # if seed_idx != "a_tmp":
            #     continue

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
            outputs = torch.cat([outputs_r, outputs_g, outputs_b], dim=1)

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
            t_test.set_postfix(psnr_value=torch.mean(psnr_value).item(), ssim_value=torch.mean(ssim_value).item())

            # Collect per-seed metrics
            per_seed_metrics.append({
                "seed": str(seed_idx),
                "loss": float(loss.item()),
                "psnr_mean": float(torch.mean(psnr_value).item()),
                "ssim_mean": float(torch.mean(ssim_value).item())
            })

            save_lightfield(rec, batch_y, seed_idx, psnr_value, ssim_value, (numSupViewsYX[0], numSupViewsYX[1]))
            cv2.imwrite(os.path.join(hologram_dir, f"{seed_idx}_({torch.mean(psnr_value).item():.3f}_{np.mean(torch.mean(ssim_value).item()):.3f}).png"),
                        toSave((outputs % (2 * torch.pi) / (2 * torch.pi))[0, ...].permute(1, 2, 0))[..., ::-1])    # hologram (scene_(psnr,ssim)))

        epoch_test_loss = accumulate_test_loss / len(test_loader)
        epoch_test_psnr = accumulate_test_psnr / len(test_loader)
        epoch_test_ssim = accumulate_test_ssim / len(test_loader)
        print('Test Loss: {:.4f} PSNR: {:.4f} SSIM: {:.4f}\n'.format( epoch_test_loss, epoch_test_psnr, epoch_test_ssim))

        # Save JSON metrics
        summary = {
            "loss_mean": float(epoch_test_loss),
            "psnr_mean": float(epoch_test_psnr),
            "ssim_mean": float(epoch_test_ssim)
        }
        save_performance_json(summary, per_seed_metrics, save_dir="../results/lf_test",)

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


if __name__ == '__main__':
    # ============================================================================
    # COMMAND LINE ARGUMENTS
    # ============================================================================
    parser = argparse.ArgumentParser(description="Light Field Holography Training Script")
    parser.add_argument("--dataset_type", type=str, default="LFDD",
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
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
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
    H, W = 1024, 1024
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
    print(f"Checkpoints read from: {checkpoint_dir_r}")
    test_model(model_r, model_g, model_b, dataloaderTest, criterion, numSupViewsYX)

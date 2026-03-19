import os.path

import imageio
import torch.optim as optim
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from loss_holo import *
from dataset_holo import *
from util import *
import torch
import torch.nn as nn
import wandb
import tqdm
import json
import time
import torchinfo
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure as msssim
from varifocal.code.models.networks import RenderHolo, RenderHolo_Final


# Description: PyTorch inference information, 32 bits
def measure_complexity(model_r, model_g, model_b, test_loader):
    model_r.eval()
    model_g.eval()
    model_b.eval()

    # Create dummy input matching the actual data format
    inputs, scene_name_file = next(iter(test_loader))
    inputs = inputs.to(device)
    shape = inputs.shape
    print("Inputs shape:", inputs.shape)

    # # Print model structure
    # print("Model Structure:")
    # print(model_r)
    # print("\n" + "=" * 60)

    # Get model complexity using torchinfo
    info_r = torchinfo.summary(model_r, input_data=inputs[:, (0, 3), ...], verbose=False)
    info_g = torchinfo.summary(model_g, input_data=inputs[:, (1, 3), ...], verbose=False)
    info_b = torchinfo.summary(model_b, input_data=inputs[:, (2, 3), ...], verbose=False)
    info_deepfocus = torchinfo.summary(model_r.DeepFocus, input_data=inputs[:, (0, 3), ...], verbose=False)

    # Extract complexity metrics
    total_macs_r = info_r.total_mult_adds
    total_params_r = info_r.total_params
    total_macs_g = info_g.total_mult_adds
    total_params_g = info_g.total_params
    total_macs_b = info_b.total_mult_adds
    total_params_b = info_b.total_params
    total_macs_deepfocus = info_deepfocus.total_mult_adds
    total_params_deepfocus = info_deepfocus.total_params

    # Total parameters: add them up and eliminate extra two deep focus parameters
    # Since DeepFocus is shared, we count it only once
    total_params = (total_params_r + total_params_g + total_params_b) - (2 * total_params_deepfocus)
    
    # Print parameter breakdown
    print(f"Parameters - R model: {total_params_r:,}")
    print(f"Parameters - G model: {total_params_g:,}")
    print(f"Parameters - B model: {total_params_b:,}")
    print(f"Parameters - DeepFocus (shared): {total_params_deepfocus:,}")
    print(f"Total unique parameters: {total_params:,}")

    # Total FLOPs: add them up
    # For inference, we need to run each model once, including the shared DeepFocus
    total_macs = total_macs_r + total_macs_g + total_macs_b
    total_flops = total_macs * 2  # Multiply-Add counts as 2 FLOPs
    
    # Print FLOPs breakdown
    print(f"MACs - R model: {total_macs_r:,}")
    print(f"MACs - G model: {total_macs_g:,}")
    print(f"MACs - B model: {total_macs_b:,}")
    print(f"MACs - DeepFocus (per use): {total_macs_deepfocus:,}")
    print(f"Total MACs: {total_macs:,}")
    print(f"Total FLOPs: {total_flops:,}")

    # Measure the average running time on GPU
    print("\nMeasuring inference time...")
    num_samples = min(10, len(test_loader))  # Limit to 10 samples for timing
    timing_results = {
        "r_model": [],
        "g_model": [],
        "b_model": [],
        "combined": []
    }
    
    with torch.no_grad():
        # Warmup run
        print("Performing warmup runs...")
        for _ in range(5):
            inputs = torch.randn(shape, device=device)
            model_r(inputs[:, (0, 3), ...])
            model_g(inputs[:, (1, 3), ...])
            model_b(inputs[:, (2, 3), ...])

        # Actual timing
        print(f"Measuring inference time over {num_samples} samples...")
        t_test = tqdm.tqdm(test_loader, total=num_samples)
        for i, (inputs, scene_name_file) in enumerate(t_test):
            if i >= num_samples:
                break
                
            inputs = inputs.to(device)  # N(C+1)HW
            
            # Time R model
            torch.cuda.synchronize()
            start_time = time.time()
            outputs_r, focal_stack_r, _ = model_r(inputs[:, (0, 3), ...])
            torch.cuda.synchronize()
            r_time = time.time() - start_time
            timing_results["r_model"].append(r_time)
            
            # Time G model
            torch.cuda.synchronize()
            start_time = time.time()
            outputs_g, focal_stack_g, _ = model_g(inputs[:, (1, 3), ...])
            torch.cuda.synchronize()
            g_time = time.time() - start_time
            timing_results["g_model"].append(g_time)
            
            # Time B model
            torch.cuda.synchronize()
            start_time = time.time()
            outputs_b, focal_stack_b, _ = model_b(inputs[:, (2, 3), ...])
            torch.cuda.synchronize()
            b_time = time.time() - start_time
            timing_results["b_model"].append(b_time)
            
            # Combined time (all three models)
            torch.cuda.synchronize()
            start_time = time.time()
            outputs_r, focal_stack_r, _ = model_r(inputs[:, (0, 3), ...])
            outputs_g, focal_stack_g, _ = model_g(inputs[:, (1, 3), ...])
            outputs_b, focal_stack_b, _ = model_b(inputs[:, (2, 3), ...])
            torch.cuda.synchronize()
            combined_time = time.time() - start_time
            timing_results["combined"].append(combined_time)
            

    # Calculate statistics
    avg_r_time = np.mean(timing_results["r_model"])
    avg_g_time = np.mean(timing_results["g_model"])
    avg_b_time = np.mean(timing_results["b_model"])
    avg_combined_time = np.mean(timing_results["combined"])
    
    # Print timing results
    print("\nInference Time Results:")
    print(f"R model: {avg_r_time*1000:.2f} ms")
    print(f"G model: {avg_g_time*1000:.2f} ms")
    print(f"B model: {avg_b_time*1000:.2f} ms")
    print(f"Combined: {avg_combined_time*1000:.2f} ms")

    # Save the results as json: model info, input details
    results = {
        "model_info": {
            "model_name": net_name,
            "input_shape": list(inputs.shape),
            "precision": "float32"
        },
        "computational_complexity": {
            "total_flops": int(total_flops),
            "total_parameters": int(total_params),
            "breakdown": {
                "r_model": {
                    "parameters": int(total_params_r),
                    "macs": int(total_macs_r),
                    "flops": int(total_macs_r * 2)
                },
                "g_model": {
                    "parameters": int(total_params_g),
                    "macs": int(total_macs_g),
                    "flops": int(total_macs_g * 2)
                },
                "b_model": {
                    "parameters": int(total_params_b),
                    "macs": int(total_macs_b),
                    "flops": int(total_macs_b * 2)
                },
                "deepfocus_shared": {
                    "parameters": int(total_params_deepfocus),
                    "macs": int(total_macs_deepfocus),
                    "flops": int(total_macs_deepfocus * 2)
                }
            }
        },
        "inference_time_ms": {
            "r_model": float(avg_r_time * 1000),
            "g_model": float(avg_g_time * 1000),
            "b_model": float(avg_b_time * 1000),
            "combined": float(avg_combined_time * 1000)
        }

    }

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    # Save results to JSON file
    output_file = os.path.join(results_dir, f"{net_name}_complexity.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Results added to {output_file}")

if __name__ == '__main__':
    # select GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    device = torch.device('cuda:0')

    net_name = "YNet+SingleColor"
    # net_name = "YNet+SingleColor_wo_EC"
    # net_name = "UNet+SingleColor"
    # net_name = "UNet+SingleColor_w_EC"
    # net_name = "E2E_UNet"

    # save data directories
    checkpoint_dir_r = f"./checkpoint/{net_name}/r"
    checkpoint_dir_g = f"./checkpoint/{net_name}/g"
    checkpoint_dir_b = f"./checkpoint/{net_name}/b"
    checkpoint_deepfocus_dir = f"checkpoint"

    N = 8  # number of images in each input focal stack
    N_mid = N // 2 - 1
    film_len_dist = 0.017  # distance between camera film plane and camera lens plane
    depth = np.linspace(start=.003 + .2, stop=-.003 + .2, num=N, dtype=np.float32)
    fs_index = np.linspace(start=0, stop=39, num=N, dtype=np.uint8)
    # depth = depth - depth[N_mid]
    # dp_focal_original = 1 / depth
    # dp_focal_original = np.linspace(start=0.1, stop=4.0, num=N)  # focal distance between 0.1 and 4.0 diopters, with step 0.1 diopters

    depthScale = 12.  # divide input depth map by this value # should maintain global relative depth
    diopterScale = 4.  # divide input diopter map by this value # should maintain global relative diopter

    # other parameters
    H_org_train, W_org_train = 512, 512
    H_org_test, W_org_test = 1024, 1024
    H_train, W_train = 1024, 1024
    H_test, W_test = 1024, 1024

    # angular spectrum propagator
    WAVE_LENGTH_COLOR_R, WAVE_LENGTH_COLOR_G, WAVE_LENGTH_COLOR_B = 638 * 1e-9, 520 * 1e-9, 450 * 1e-9
    pixel_pitch = 6.4 * 1e-6
    color = "rgb"
    color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
    C = 1 if color.lower() in ["r", "g", "b"] else 3  # process each channel separately
    wavelength = np.array([[[WAVE_LENGTH_COLOR_R,
                             WAVE_LENGTH_COLOR_G,
                             WAVE_LENGTH_COLOR_B]]])  # 11C
    wavelength_r = wavelength[..., 0, None]
    wavelength_g = wavelength[..., 1, None]
    wavelength_b = wavelength[..., 2, None]

    propagator_r = Angular_Spectrum_Method(wave_length=wavelength_r,
                                           slm_resolution=(H_test, W_test),  #  (row, column)
                                           pixel_pitch=pixel_pitch,
                                           gpu_id=device,
                                           linear_convolution=True)
    propagator_g = Angular_Spectrum_Method(wave_length=wavelength_g,
                                           slm_resolution=(H_test, W_test),  #  (row, column)
                                           pixel_pitch=pixel_pitch,
                                           gpu_id=device,
                                           linear_convolution=True)
    propagator_b = Angular_Spectrum_Method(wave_length=wavelength_b,
                                           slm_resolution=(H_test, W_test),  #  (row, column)
                                           pixel_pitch=pixel_pitch,
                                           gpu_id=device,
                                           linear_convolution=True)

    # model_r = RenderHolo_Final(propagator=propagator_r, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N_mid, color="r").to(device)
    # model_g = RenderHolo_Final(propagator=propagator_g, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N_mid, color="g").to(device)
    # model_b = RenderHolo_Final(propagator=propagator_b, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N_mid, color="b").to(device)
    model_r = RenderHolo(propagator=propagator_r, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N_mid, color="r").to(device)
    model_g = RenderHolo(propagator=propagator_g, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N_mid, color="g").to(device)
    model_b = RenderHolo(propagator=propagator_b, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N_mid, color="b").to(device)


    criterion = nn.MSELoss()
    transform = None
    test_dataset = dataset_png("../rgbd-test-small/tmp_rgb/",
                               "../rgbd-test-small/tmp_depth/",
                               H_test, W_test,
                               depthScale, diopterScale, transform, color)

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=8)

    # # Train or test the model
    # model_r.load_state_dict(torch.load(os.path.join(checkpoint_dir_r, 'model_holo.pth'),
    #                                    weights_only=False, map_location=device))
    # model_g.load_state_dict(torch.load(os.path.join(checkpoint_dir_g, 'model_holo.pth'),
    #                                    weights_only=False, map_location=device))
    # model_b.load_state_dict(torch.load(os.path.join(checkpoint_dir_b, 'model_holo.pth'),
    #                                    weights_only=False, map_location=device))
    # model_r.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), map=device)
    # model_g.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), map=device)
    # model_b.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), map=device)
    # test_model(model_r, model_g, model_b, test_loader)
    measure_complexity(model_r, model_g, model_b, test_loader)
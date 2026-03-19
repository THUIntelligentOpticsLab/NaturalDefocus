import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
import numpy as np
import time
import os
from PIL import Image
import matplotlib.pyplot as plt
import math
import tqdm
from util_pytorch import *
from preprocess_pytorch import *
from model import DeepFocusModel

# --- Configuration ---
# DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DEVICE = torch.device("cpu")
# dataset_type = "DFDataset"
dataset_type = "LFDS"
# dataset_type = "LFDD"
DATA_PATH = '../../data_lightfield'
numInputViews = 9
VERSION = f"llf4d-pytorch_{dataset_type}"

if numInputViews == 9:
    # RESTORE_LOGS_DIR = "../../model/saved_models-llf4d-9inputs/select/"
    RESTORE_LOGS_DIR = f"./saved_models-{VERSION}/"
elif numInputViews == 5:
    RESTORE_LOGS_DIR = "../../model/saved_models-llf4d-5inputs/select/"
else:
    raise ValueError("No trained model is available for the selected input views")

startSceneIDXTest, endSceneIDXTest = 65, 84

LOGS_DIR = f"./saved_models-{VERSION}/"
IMGS_DIR = f"./results-{VERSION}/"
PSNR_FN = f"./results-{VERSION}/test_PSNRs-{VERSION}.txt"
SSIM_FN = f"./results-{VERSION}/test_SSIMs-{VERSION}.txt"
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(IMGS_DIR, exist_ok=True)

EXPORT_RESULT_IMAGES = True
EXPORT_8BIT_PNG = False
EXPORT_16BIT_TIFF = True

LEARNING_RATE = 1e-4
# LEARNING_RATE = 3e-4
BATCH_SIZE = 1
# NUM_EPOCHS = 500
NUM_EPOCHS = 1000
RENORM_SCALE = 1.0
RENORMALIZE_INPUT = True

INTERLEAVE_RATE = 1
USE_LOG_L2_BOTH = True

numViewsYX = [9, 9]
numViews = numViewsYX[0] * numViewsYX[1]
HalfViewY, HalfViewX = (numViewsYX[0] - 1) // 2, (numViewsYX[1] - 1) // 2

if numInputViews == 9:
    inputView_list = [0, HalfViewX, numViewsYX[1] - 1,
                      HalfViewY * numViewsYX[1], (numViews - 1) // 2, HalfViewY * numViewsYX[1] + numViewsYX[1] - 1,
                      (numViewsYX[0] - 1) * numViewsYX[1], (numViewsYX[0] - 1) * numViewsYX[1] + HalfViewX, numViews - 1]
elif numInputViews == 5:
    inputView_list = [0, numViewsYX[1] - 1, (numViews - 1) // 2, (numViewsYX[0] - 1) * numViewsYX[1], numViews - 1]
else:
    raise ValueError("You need to define the input view list")

outputView_list = [view for view in range(numViews) if view not in inputView_list]

LOAD_RGBD = True
REPORT_QUALITY = True
full_color = True
imH, imW = 512, 512
H_test, W_test = imH, imW
C = 3
depthScale = 12.0
diopterScale = 2.2

# --- Main ---
def main():
    # --- Data Loading ---
    validSceneIdxListTest = np.arange(startSceneIDXTest, endSceneIDXTest + 1)
    # dataset_test = DF_LightFieldDataset_preload(DATA_PATH, H_test, W_test, imH, imW, numViewsYX, validSceneIdxListTest, C, depthScale, diopterScale, inputView_list, outputView_list, DEVICE, full_color)
    # dataloaderTest = DataLoader(dataset_test, batch_size=BATCH_SIZE, shuffle=False)

    DF_DATA_PATH = '../../data_lightfield'
    LFDD_data_path = "../../LFDD"
    LFDS_data_path = "../../LFDS"
    OLAS_test_data_path = "../../lightfield-test_small"
    LFDD_test_data_path = "../../lightfield-test_small_LFDD"
    LFDS_test_data_path = "../../lightfield-test_small_LFDS"

    if dataset_type == "DFDataset":
        DF_dataset_test = DF_LightFieldDataset_preload(
            DF_DATA_PATH, H_test, W_test, imH, imW, numViewsYX,
            validSceneIdxListTest, 3, depthScale, diopterScale,
            inputView_list, DEVICE, True,
            outputView_list
        )
        DF_OLAS_test_dataset = ConcatDataset([DF_dataset_test])
    elif dataset_type == "LFDD":
        LFDD_test_dataset = OLASLightFieldDataset_preload(LFDD_test_data_path, inputView_list,
                                                          outputView_list, H_test, W_test,
                                                          fullColor=True, ROIViewsYX=numViewsYX,
                                                          return_scene=False, transform=False)
        DF_OLAS_test_dataset = ConcatDataset([LFDD_test_dataset])
    elif dataset_type == "LFDS":
        LFDS_test_dataset = OLASLightFieldDataset_preload(LFDS_test_data_path, inputView_list,
                                                          outputView_list, H_test, W_test,
                                                          fullColor=True, ROIViewsYX=numViewsYX,
                                                          return_scene=False, transform=False)
        DF_OLAS_test_dataset = ConcatDataset([LFDS_test_dataset])
    else:
        raise ValueError(f"Invalid dataset type: {dataset_type}")

    dataloaderTest = DataLoader(DF_OLAS_test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- Model, Optimizer, Loss ---
    input_dim = 2 * numInputViews
    output_dim = len(outputView_list)
    model = DeepFocusModel(input_dim, output_dim, INTERLEAVE_RATE, RENORMALIZE_INPUT, RENORM_SCALE).to(DEVICE)

    criterion = nn.MSELoss()

    print("Loading pre-trained model...")
    try:
        model.load_state_dict(torch.load(os.path.join(RESTORE_LOGS_DIR, "model_best.pth")))
    except FileNotFoundError:
        print("PyTorch model not found, continuing without loading.")
    except Exception as e:
        print(f"Error loading model: {e}")

    print("--- Testing ---")
    model.eval()
    avg_psnr, avg_ssim = 0, 0
    with torch.no_grad():
        for i, (test_x, test_y) in enumerate(dataloaderTest):
            test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)  # N, numInputViews, 4, H, W / N, numOutputViews, 3, H, W
            test_x_r = test_x[:, :, (0, 3)].reshape(-1, input_dim, H_test, W_test)  # N, numInputViews*2, H, W
            test_x_g = test_x[:, :, (1, 3)].reshape(-1, input_dim, H_test, W_test)
            test_x_b = test_x[:, :, (2, 3)].reshape(-1, input_dim, H_test, W_test)
            # test_y_r = test_y[:, :, 0].reshape(-1, input_dim, H_test, W_test)    # N, numOutputViews, H, W
            # test_y_g = test_y[:, :, 1].reshape(-1, input_dim, H_test, W_test)
            # test_y_b = test_y[:, :, 2].reshape(-1, input_dim, H_test, W_test)

            prediction_r = model(test_x_r)  # N numOutputViews H W
            prediction_g = model(test_x_g)  # N numOutputViews H W
            prediction_b = model(test_x_b)  # N numOutputViews H W

            prediction = torch.stack([prediction_r, prediction_g, prediction_b], dim=2)  # N numOutputViews 3 H W
            loss = criterion(prediction, test_y)

            # N*numOutputViews 3 H W
            psnr = cal_psnr_focalstack(prediction.reshape(-1, 3, H_test, W_test), test_y.reshape(-1, 3, H_test, W_test))
            ssim = cal_ssim_focalstack(prediction.reshape(-1, 3, H_test, W_test), test_y.reshape(-1, 3, H_test, W_test))
            avg_psnr += psnr
            avg_ssim += ssim

            print(f"Scene {i}: PSNR: {psnr:.4f}, SSIM: {ssim:.4f}, Loss: {loss.item():.4f}")

            if EXPORT_RESULT_IMAGES:
                scene_name = f"scene_{i:04d}"
                os.makedirs(os.path.join(IMGS_DIR, scene_name), exist_ok=True)
                cv2.imwrite(os.path.join(IMGS_DIR, scene_name, "rec.png"), prediction[0, 35].permute(1, 2, 0).detach().cpu().numpy()[...,  ::-1]*255)
                # ... (image saving logic needs to be adapted for batches)

    avg_psnr /= len(dataloaderTest)
    avg_ssim /= len(dataloaderTest)
    print(f"Average PSNR: {avg_psnr:.4f}, Average SSIM: {avg_ssim:.4f}")

    with open(PSNR_FN, 'w') as f:
        f.write(str(avg_psnr))
    with open(SSIM_FN, 'w') as f:
        f.write(str(avg_ssim))

if __name__ == '__main__':
    main()
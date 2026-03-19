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
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODE = "TRAIN"  # "TRAIN" or "TEST"
RESTORE_TRAINED_MODEL = False
DATA_PATH = '../../data_lightfield'
numInputViews = 9

if RESTORE_TRAINED_MODEL:
    if numInputViews == 9:
        # RESTORE_LOGS_DIR = "../../model/saved_models-llf4d-9inputs/select/"
        RESTORE_LOGS_DIR = "./saved_models-llf4d-pytorch/saved_models-llf4d-9inputs/select/"
    elif numInputViews == 5:
        RESTORE_LOGS_DIR = "../../model/saved_models-llf4d-5inputs/select/"
    else:
        raise ValueError("No trained model is available for the selected input views")

startSceneIDXTrain, endSceneIDXTrain = 0, 65
startSceneIDXTest, endSceneIDXTest = 65, 84

# VERSION = "llf4d-pytorch_DFDataset"
# VERSION = "llf4d-pytorch_LFDD"
VERSION = "llf4d-pytorch_LFDS"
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
BATCH_SIZE = 2
# NUM_EPOCHS = 500
NUM_EPOCHS = 10000
RENORM_SCALE = 1.0
RENORMALIZE_INPUT = True

INTERLEAVE_RATE = 1
USE_LOG_L2_BOTH = True
USE_LOG_L1_BOTH = False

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
full_color_train = False
full_color_test = True
imH, imW = 512, 512
H_train, W_train = 512, 512
H_test, W_test = imH, imW
C = 3
depthScale = 12.0
diopterScale = 2.2

# --- Main ---
def main():
    # --- Data Loading ---
    validSceneIdxListTrain = np.arange(startSceneIDXTrain, endSceneIDXTrain + 1)
    validSceneIdxListTest = np.arange(startSceneIDXTest, endSceneIDXTest + 1)
    # dataset_train = DF_LightFieldDataset_preload(DATA_PATH, H_train, W_train, imH, imW, numViewsYX, validSceneIdxListTrain, C, depthScale, diopterScale, inputView_list, outputView_list, DEVICE, full_color_train)
    # dataset_test = DF_LightFieldDataset_preload(DATA_PATH, H_test, W_test, imH, imW, numViewsYX, validSceneIdxListTest, C, depthScale, diopterScale, inputView_list, outputView_list, DEVICE, full_color_test)
    # dataloaderTrain = DataLoader(dataset_train, batch_size=BATCH_SIZE, shuffle=True)
    # dataloaderTest = DataLoader(dataset_test, batch_size=BATCH_SIZE, shuffle=False)

    DF_DATA_PATH = '../../data_lightfield'
    LFDD_data_path = "../../LFDD"
    LFDS_data_path = "../../LFDS"
    OLAS_test_data_path = "../../lightfield-test_small"
    LFDD_test_data_path = "../../lightfield-test_small_LFDD"
    LFDS_test_data_path = "../../lightfield-test_small_LFDS"
    # DF_dataset_train = DF_LightFieldDataset_preload(
    #     DF_DATA_PATH, H_train, W_train, imH, imW, numViewsYX,
    #     validSceneIdxListTrain, 3, depthScale, diopterScale,
    #     inputView_list=inputView_list,
    #     device=DEVICE, full_color=full_color_train,
    #     supervisionView_list=outputView_list
    # )
    # LFDD_train_dataset = OLASLightFieldDataset_preload(LFDD_data_path, inputView_list, outputView_list, H_train, W_train, fullColor=full_color_train, ROIViewsYX=numViewsYX, return_scene=False)
    LFDS_train_dataset = OLASLightFieldDataset_preload(LFDS_data_path, inputView_list, outputView_list, H_train, W_train, fullColor=full_color_train, ROIViewsYX=numViewsYX, return_scene=False)
    DF_OLAS_train_dataset = ConcatDataset([LFDS_train_dataset])
    dataloaderTrain = DataLoader(DF_OLAS_train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # DF_dataset_test = DF_LightFieldDataset_preload(
    #     DF_DATA_PATH, H_test, W_test, imH, imW, numViewsYX,
    #     validSceneIdxListTest, 3, depthScale, diopterScale,
    #     inputView_list, DEVICE, full_color_test,
    #     outputView_list
    # )
    # OLAS_test_dataset = OLASLightFieldDataset_preload(OLAS_test_data_path, inputView_list, outputView_list, H_test, W_test, fullColor=full_color_test, ROIViewsYX=numViewsYX, return_scene=False)
    # LFDD_test_dataset = OLASLightFieldDataset_preload(LFDD_test_data_path, inputView_list, outputView_list, H_test, W_test, fullColor=full_color_test, ROIViewsYX=numViewsYX, return_scene=False)
    LFDS_test_dataset = OLASLightFieldDataset_preload(LFDS_test_data_path, inputView_list, outputView_list, H_test, W_test, fullColor=full_color_test, ROIViewsYX=numViewsYX, return_scene=False)
    DF_OLAS_test_dataset = ConcatDataset([LFDS_test_dataset])
    dataloaderTest = DataLoader(DF_OLAS_test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- Model, Optimizer, Loss ---
    input_dim = 2 * numInputViews
    output_dim = len(outputView_list)
    model = DeepFocusModel(input_dim, output_dim, INTERLEAVE_RATE, RENORMALIZE_INPUT, RENORM_SCALE).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    if USE_LOG_L1_BOTH:
        criterion = nn.L1Loss()
    else: # Default to L2
        criterion = nn.MSELoss()

    if RESTORE_TRAINED_MODEL:
        print("Loading pre-trained model...")
        try:
            model.load_state_dict(torch.load(os.path.join(RESTORE_LOGS_DIR, "model_epoch_1000.pth")))
        except FileNotFoundError:
            print("PyTorch model not found, continuing without loading.")
        except Exception as e:
            print(f"Error loading model: {e}")

    print("--- Training ---")
    min_loss = float("inf")
    for epoch in range(NUM_EPOCHS):
        model.train()
        t_train = tqdm.tqdm(dataloaderTrain)
        t_train.set_description(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        for i, (batch_x, batch_y) in enumerate(t_train):
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            batch_x = batch_x.reshape(-1, input_dim, H_train, W_train)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            psnr = cal_psnr_focalstack(outputs.detach(), batch_y.detach())

            t_train.set_postfix(loss=loss.item(), psnr=psnr.item())
            loss.backward()
            optimizer.step()

        if epoch % 100 == 0:
            torch.save(model.state_dict(), os.path.join(LOGS_DIR, f'model_epoch_{epoch+1}.pth'))

        if epoch % 50 == 0:
            print("--- Testing ---")
            model.eval()
            avg_loss, avg_psnr, avg_ssim = 0, 0, 0
            with torch.no_grad():
                for i, (test_x, test_y) in enumerate(dataloaderTest):
                    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)   # N, numInputViews, 4, H, W / N, numOutputViews, 3, H, W
                    test_x_r = test_x[:, :, (0, 3)].reshape(-1, input_dim, H_test, W_test) # N, numInputViews*2, H, W
                    test_x_g = test_x[:, :, (1, 3)].reshape(-1, input_dim, H_test, W_test)
                    test_x_b = test_x[:, :, (2, 3)].reshape(-1, input_dim, H_test, W_test)
                    # test_y_r = test_y[:, :, 0].reshape(-1, input_dim, H_test, W_test)    # N, numOutputViews, H, W
                    # test_y_g = test_y[:, :, 1].reshape(-1, input_dim, H_test, W_test)
                    # test_y_b = test_y[:, :, 2].reshape(-1, input_dim, H_test, W_test)

                    prediction_r = model(test_x_r)  # N numOutputViews H W
                    prediction_g = model(test_x_g)  # N numOutputViews H W
                    prediction_b = model(test_x_b)  # N numOutputViews H W

                    prediction = torch.stack([prediction_r, prediction_g, prediction_b], dim=2) # N numOutputViews 3 H W
                    loss = criterion(prediction, test_y)

                    # N*numOutputViews 3 H W
                    psnr = cal_psnr_focalstack(prediction.reshape(-1, 3, H_test, W_test), test_y.reshape(-1, 3, H_test, W_test))
                    ssim = cal_ssim_focalstack(prediction.reshape(-1, 3, H_test, W_test), test_y.reshape(-1, 3, H_test, W_test))
                    avg_psnr += psnr
                    avg_ssim += ssim
                    avg_loss += loss.item()

                    print(f"Scene {i}: PSNR: {psnr:.4f}, SSIM: {ssim:.4f}, Loss: {loss.item():.4f}")

                    if EXPORT_RESULT_IMAGES:
                        scene_name = f"scene_{i:04d}"
                        os.makedirs(os.path.join(IMGS_DIR, scene_name), exist_ok=True)
                        cv2.imwrite(os.path.join(IMGS_DIR, scene_name, "rec.png"),
                                    prediction[0, 35].permute(1, 2, 0).detach().cpu().numpy()[..., ::-1]*255)
                        # ... (image saving logic needs to be adapted for batches)

            avg_psnr /= len(dataloaderTest)
            avg_ssim /= len(dataloaderTest)
            avg_loss /= len(dataloaderTest)
            print(f"Average PSNR: {avg_psnr:.4f}, Average SSIM: {avg_ssim:.4f}")

            if avg_loss < min_loss:
                min_loss = avg_loss
                print("Saving best model...")
                torch.save(model.state_dict(), os.path.join(LOGS_DIR, f'model_best.pth'))

            with open(PSNR_FN, 'w') as f:
                f.write(str(avg_psnr))
            with open(SSIM_FN, 'w') as f:
                f.write(str(avg_ssim))

if __name__ == '__main__':
    main()
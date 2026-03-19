import os
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from dataset_deepfocus import *
from util import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from models.networks import DeepFocusModel
import datetime

from dataset_holo import dataset_png, dataset_png_trans


def obtain_alpha(fullcolor, alpha_value=0.5, threshold=10/255.):
    # fullcolor: [N, 40, C, H, W]
    # alpha_map: [N, 40, 1, H, W]
    alpha_map = (torch.mean(fullcolor, dim=2, keepdim=True) > threshold).float() * alpha_value

    return alpha_map

def save_results(data, dir, name):
    N, D, C, H, W = data.shape
    assert N == 1

    name_wo_ext = name[0].split('.')[0]
    data = data.cpu().numpy()

    for d in range(D):
        img = data[0, d, ::-1, ...].transpose(1, 2, 0)  # BGR
        cv2.imwrite(os.path.join(dir, f"{name_wo_ext}_{d}.png"), img*255)



def test_model(model, test_loader, dir):
    model.eval()
    with torch.no_grad():
        t_test = tqdm.tqdm(test_loader)
        for inputs_front_fullcolor, inputs_rear_fullcolor, alpha_value, name in t_test:
            # an example of name: a.png
            inputs_front_fullcolor = inputs_front_fullcolor.to(device)  # [N, 4, H, W]
            inputs_front_red = inputs_front_fullcolor[:, [0, 3], ...]
            inputs_front_green = inputs_front_fullcolor[:, [1, 3], ...]
            inputs_front_blue = inputs_front_fullcolor[:, [2, 3], ...]

            inputs_rear_fullcolor = inputs_rear_fullcolor.to(device)  # [N, 4, H, W]
            inputs_rear_red = inputs_rear_fullcolor[:, [0, 3], ...]
            inputs_rear_green = inputs_rear_fullcolor[:, [1, 3], ...]
            inputs_rear_blue = inputs_rear_fullcolor[:, [2, 3], ...]

            outputs_front_red = model(inputs_front_red) # [N, 40, H, W]
            outputs_front_green = model(inputs_front_green) # [N, 40, H, W]
            outputs_front_blue = model(inputs_front_blue) # [N, 40, H, W]
            outputs_front_fullcolor = torch.stack([outputs_front_red, outputs_front_green, outputs_front_blue], dim=2)    # [N, 40, 3, H, W]
            outputs_rear_red = model(inputs_rear_red) # [N, 40, H, W]
            outputs_rear_green = model(inputs_rear_green) # [N, 40, H, W]
            outputs_rear_blue = model(inputs_rear_blue) # [N, 40, H, W]
            outputs_rear_fullcolor = torch.stack([outputs_rear_red, outputs_rear_green, outputs_rear_blue], dim=2)    # [N, 40, 3, H, W]

            # front and rear alpha blending
            alpha_map = obtain_alpha(outputs_front_fullcolor, alpha_value=alpha_value, threshold=20/255.)
            outputs_fullcolor = outputs_front_fullcolor * alpha_map + outputs_rear_fullcolor * (1 - alpha_map)

            save_results(outputs_fullcolor, dir, name)
            # save_results(outputs_rear_fullcolor, dir, name)
            # save_results(outputs_front_fullcolor, dir, name)

if __name__ == '__main__':
    print(datetime.datetime.now())

    # select GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1'

    # select data
    front_rgb_dir = "../rgbd-test-small/Trans/Trans_front_rgb"
    front_depth_dir = "../rgbd-test-small/Trans/Trans_front_depth"
    rear_rgb_dir = "../rgbd-test-small/Trans/Trans_rear_rgb"
    rear_depth_dir = "../rgbd-test-small/Trans/Trans_rear_depth"
    save_dir = "../results/rec_images/deepfocus_trans"
    os.makedirs(save_dir, exist_ok=True)

    # save data directories
    checkpoint_dir = "../checkpoint"
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    # hyperparameters
    LEARNING_RATE = 1e-4
    RENORM_SCALE = 1.0
    RENORMALIZE_INPUT = True

    # interleaving rate
    INTERLEAVE_RATE = 1

    # decide what data to load
    LOAD_RGBD = True
    LOAD_FS = True  # set True if ground truth defocus images are available

    N = 40  # number of images in each input focal stack
    film_len_dist = 0.017  # distance between camera film plane and camera lens plane
    dp_focal_original = np.linspace(start=0.1, stop=4.0, num=N)  # focal distance between 0.1 and 4.0 diopters, with step 0.1 diopters
    fov = 20 * np.pi / 180  # field of view of the original images
    D = 0.004  # pupil diameter of the original images

    C = 3  # process each channel separately
    depthScale = 12.  # divide input depth map by this value # should maintain global relative depth
    diopterScale = 4.  # divide input diopter map by this value # should maintain global relative diopter
    crop_width = 0  # crop on each side before computing PSNR

    # other parameters
    imH, imW = 512, 512  # size of original images
    H, W = imH, imW  # no need to extract patches for test

    seed_torch(42)
    # Device configuration
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Model, loss function, optimizer
    model = DeepFocusModel(input_dim=2, output_dim=N, interleave_rate=INTERLEAVE_RATE).to(device)
    # model = torch.compile(model)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Dataset
    test_dataset = dataset_png_trans(front_rgb_dir, front_depth_dir, rear_rgb_dir, rear_depth_dir, H, W, depthScale, diopterScale, transform=None, color_channel="rgb")
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, pin_memory=True, num_workers=0)

    if INTERLEAVE_RATE > 1:
        model.load_state_dict(torch.load(os.path.join("../checkpoint/", f'model_deepfocus_eval_inte({INTERLEAVE_RATE})_best.pth'), weights_only=False, map_location=device))
        print(f"model_deepfocus_eval_inte({INTERLEAVE_RATE})_best.pth")

    else:
        model.load_state_dict(torch.load(os.path.join("../checkpoint/", f'model_deepfocus_eval_best.pth'), weights_only=False, map_location=device))
        print(f"model_deepfocus_eval_best.pth")

    # Train or test the model
    test_model(model, test_loader, save_dir)

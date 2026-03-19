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

print(datetime.datetime.now())

# select GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1'


def log_l2(predictions, labels, criterion):
    rmse_intensity = criterion(labels, predictions)
    psnr_intensity = 20 * log10(RENORM_SCALE) - 10 * log10(rmse_intensity)

    labels_dx, labels_dy = calImageGradients(labels)
    preds_dx, preds_dy = calImageGradients(predictions)
    rmse_grad_x, rmse_grad_y = criterion(labels_dx, preds_dx), \
        criterion(labels_dy, preds_dy)
    psnr_grad_x, psnr_grad_y = -20 * log10(RENORM_SCALE) + 10 * log10(rmse_grad_x), \
                               -20 * log10(RENORM_SCALE) + 10 * log10(rmse_grad_y)
    loss = -psnr_intensity + 0.5 * (psnr_grad_x + psnr_grad_y)
    # loss = -psnr_intensity
    # print(-psnr_intensity)
    # print(0.5 * (psnr_grad_x + psnr_grad_y))
    return loss, psnr_intensity


def train_model(model, train_loader, test_loader, criterion, optimizer, num_epochs=25):
    avg_psnr_best = 0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        t_train = tqdm.tqdm(train_loader)
        for inputs, labels in t_train:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss, train_psnr_intensity = log_l2(outputs, labels, criterion)
            t_train.set_postfix(loss=loss.item())
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        model.eval()
        psnr_list = []
        with torch.no_grad():
            t_test = tqdm.tqdm(test_loader)
            for inputs, labels in t_test:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss, test_psnr = log_l2(outputs, labels, criterion)
                t_test.set_postfix(test_psnr=test_psnr.item())
                psnr_list.append(test_psnr.item())
        avg_psnr = np.mean(psnr_list)

        epoch_loss = running_loss / len(train_loader)
        print('Epoch {}/{} Loss: {:.4f}'.format(epoch + 1, num_epochs, epoch_loss))
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, f'model_deepfocus_eval_inte({model.interleave_rate})_(400,16).pth'))
        print("Saving model model_deepfocus_eval.pth")
        if avg_psnr > avg_psnr_best:
            avg_psnr_best = avg_psnr
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, f'model_deepfocus_eval_inte({model.interleave_rate})_best_(400,16).pth'))
            print(f"Saving model model_deepfocus_eval_best.pth with a PSNR of {avg_psnr_best}")
# select data
# DATA_PATH = './varfocal/data'
data_dir = '../data'

# save data directories
checkpoint_dir = "../checkpoint"
if not os.path.exists(checkpoint_dir):
    os.makedirs(checkpoint_dir)

# hyperparameters
LEARNING_RATE = 1e-4
RENORM_SCALE = 1.0
RENORMALIZE_INPUT = True

# interleaving rate
INTERLEAVE_RATE = 4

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
# H, W = 256, 256  # size of extracted patches for training
H, W = 128, 128  # size of extracted patches for training
# H, W = 512, 512  # size of extracted patches for training

# seed_torch(4396)
seed_torch(42)
# Device configuration
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Model, loss function, optimizer
model = DeepFocusModel(input_dim=2, output_dim=N, interleave_rate=INTERLEAVE_RATE).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Example usage:
train_dataset = dataset_exr_preload(data_dir, N, H, W, imH, imW, dp_focal_original, fov, D, 0, 109, C, depthScale, diopterScale, LOAD_FS, LOAD_RGBD)
test_dataset = dataset_exr_preload(data_dir, N, imH, imW, imH, imW, dp_focal_original, fov, D, 110, 124, C, depthScale, diopterScale, LOAD_FS, LOAD_RGBD)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, pin_memory=True, num_workers=32)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, pin_memory=True, num_workers=24)

# Train or test the model
train_model(model, train_loader, test_loader, criterion, optimizer, num_epochs=400)
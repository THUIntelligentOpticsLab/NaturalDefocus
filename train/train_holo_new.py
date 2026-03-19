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
import argparse
import sys
sys.path.append('../../../')
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure as msssim
from models.networks import RenderHolo
import datetime

print(datetime.datetime.now())

def train_model(model, model_ref, train_loader, test_loader, criterion, optimizer, num_epochs=25):
    step_train = 1
    step_test = 1
    psnr_log_l2_poh_train = log_l2()
    best_psnr = 0.0
    for epoch in range(num_epochs):
        # Validate
        model.eval()
        model_ref.eval()
        model.propagator.slm_resolution_setter((H_test, W_test))
        test_psnr_avg = 0.0
        if epoch % 5 == 0:
            with torch.no_grad():
                t_test = tqdm.tqdm(test_loader)
                for inputs in t_test:
                    inputs = inputs.to(device)  # N(C+1)HW

                    outputs, _ = model(inputs)  # NCHW, NDCHW
                    focal_stack_GT = model_ref(inputs)[:, model.fs_index.tolist(), None, ...]
                    rec_nonavg, rec = model.mfholo2focalstack_poh(outputs)  # NDCHW, FNDCHW

                    loss, test_psnr_intensity = psnr_log_l2_poh_train(rec.to(torch.float32), focal_stack_GT, criterion, 1)
                    test_psnr_avg += test_psnr_intensity/len(test_loader)
                    step_test += 1

                if best_psnr < test_psnr_avg:
                    best_psnr = test_psnr_avg
                    print("Saving best model...")
                    torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'model_holo_best.pth'))

        # Train
        model.train()
        model.DeepFocus.eval()
        model.propagator.slm_resolution_setter((H_train, W_train))
        running_loss = 0.0
        t_train_loader = tqdm.tqdm(train_loader)
        for inputs in t_train_loader:
            inputs = inputs.to(device)  # N4HW

            optimizer.zero_grad()
            outputs, focal_stack_GT = model(inputs)  # N3HW, ND3HW
            rec_nonavg, rec = model.mfholo2focalstack_poh(outputs)  # ND3HW

            loss = 0
            loss_l2, train_psnr_intensity = psnr_log_l2_poh_train(rec.to(torch.float32), focal_stack_GT, criterion, 1)
            loss += loss_l2

            loss.backward()
            optimizer.step()
            scheduler.step()
            step_train += 1

            running_loss += loss.item()
            t_train_loader.set_postfix(loss=loss.item())

        epoch_loss = running_loss / len(train_loader)
        print('Epoch {}/{} Loss: {:.4f} Test PSNR: {:.2f}'.format(epoch + 1, num_epochs, epoch_loss, best_psnr))
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'model_holo.pth'))

if __name__ == '__main__':

    # parameters from command line
    parser = argparse.ArgumentParser(description="Example script to handle command-line arguments.")
    parser.add_argument("--color", type=str, default="r", help="Specify the color (e.g., 'r', 'g', 'b', 'rgb').")
    parser.add_argument("--device", type=str, default="cuda:1", help="Specify the device.")
    parser.add_argument("--net_name", type=str, default="YNet+SingleColor_wo_EC", help="Specify the net name.")
    args = parser.parse_args()

    # select GPU
    seed_torch()
    os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1'
    # device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    device = torch.device(args.device)

    # select data
    data_path_train = '../data'
    data_path_test = '../singledata'

    # hyperparameters
    # learning_rate = 3e-4
    learning_rate = 3e-4
    # learning_rate = 3e-3
    Scale_percep = 1

    # interleaving rate
    interleave_rate = 1

    N = 8  # number of images in each input focal stack
    depth_mid = .2
    N_mid = N // 2 - 1
    film_len_dist = 0.017  # distance between camera film plane and camera lens plane
    depth = np.linspace(start=.003 + depth_mid, stop=-.003 + depth_mid, num=N, dtype=np.float32)
    fs_index = np.linspace(start=0, stop=39, num=N, dtype=np.uint8)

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
    color = args.color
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

    # checkpoint directory
    # net_name = "YNet+FullColor"
    # net_name = "YNet+SingleColor"
    # net_name = "UNet+FullColor"
    # net_name = "UNet+SingleColor"
    # net_name = "E2E_UNet"
    # net_name = "tmp2"
    # net_name = "tmp3"
    # net_name = "tmp4"
    # net_name = "tmp5"
    # net_name = "tmp6"
    # net_name = "tmp7"
    # net_name = "YNet+SingleColor_wo_EC"
    # net_name = "YNet+SingleColor_wo_EC_inte(2)"
    # net_name = "YNet+SingleColor_wo_EC_inte(4)"
    # net_name = "UNet+SingleColor_w_EC"
    net_name = args.net_name
    net_name_refer = "YNet+SingleColor_wo_EC"

    checkpoint_dir = f"../checkpoint/{net_name}/{color}"
    checkpoint_deepfocus_dir = f"../checkpoint"
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    propagator = Angular_Spectrum_Method(wave_length=wavelength,
                                         slm_resolution=(1024, 1024),  #  (row, column)
                                         pixel_pitch=pixel_pitch,
                                         gpu_id=device,
                                         linear_convolution=True)

    # Model, loss function, optimizer
    model = RenderHolo(propagator=propagator, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N_mid, color=color).to(device)
    model_ref = RenderHolo(propagator=propagator, depth=depth, fs_index=fs_index, net_name=net_name_refer, N_mid=N_mid, color=color).to(device).DeepFocus
    if "inte(2)" in net_name_refer:
        model_ref.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(2)_best.pth'), map_location=device, weights_only=False))
    elif "inte(4)" in net_name_refer:
        model_ref.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(4)_best.pth'), map_location=device, weights_only=False))
    else:
        model_ref.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), map_location=device, weights_only=False))

    if "inte(2)" in net_name:
        model.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(2)_best.pth'), map=device)
    elif "inte(4)" in net_name:
        model.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(4)_best.pth'), map=device)
    else:
        model.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), map=device)
    criterion = nn.MSELoss()
    criterion_perceptual = msssim(data_range=1.0).to(device=device)
    optimizer = optim.Adam([{'params': model.parameters(), 'lr': learning_rate}])
    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100], gamma=0.5)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[200], gamma=0.5)
    transform = True

    # Example usage:
    train_dataset = dataset_exr_preload(data_path_train, fs_index, H_train, W_train, H_org_train, W_org_train, 0,
                                129, depthScale, diopterScale, load_fs=False, transform=transform, color_channel=color)
    # test_dataset = dataset_exr_preload(data_path_test, fs_index, H_test, W_test, H_org_test, W_org_test, 0, 0,
    #                            depthScale, diopterScale, load_fs=False, transform=None, color_channel=color)
    test_dataset = dataset_th_preload("../THv1/test_384/img", "../THv1/test_384/depth",
                                      H_train, W_train, depthScale, diopterScale, transform=None, color_channel=color, return_name=False)


    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=24, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=24, pin_memory=True)

    # Train the model
    # model.load_state_dict(torch.load(os.path.join(checkpoint_dir, 'model_holo.pth'),
    #                                    weights_only=False, map_location=device))
    # num = 100 for E2E_UNet
    train_model(model, model_ref, train_loader, test_loader, criterion, optimizer, num_epochs=120)

## This file is used to compute the qualitative metrics of the methods like PSNR and SSIM over the THV1 dataset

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
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity, VisualInformationFidelity
from DISTS_pytorch import DISTS

from models.networks import RenderHolo
import datetime

print(datetime.datetime.now())

def eval_model(model_r, model_g, model_b, model_refer_r, model_refer_g, model_refer_b, test_loader):
    step_test = 1
    model_r.eval(), model_g.eval(), model_b.eval()
    model_refer_r.eval(), model_refer_g.eval(), model_refer_b.eval()
    model_r.propagator.slm_resolution_setter((H_test, W_test))
    model_g.propagator.slm_resolution_setter((H_test, W_test))
    model_b.propagator.slm_resolution_setter((H_test, W_test))
    psnr_log_l2_test = log_l2()
    lpips_tensor = LearnedPerceptualImagePatchSimilarity(net_type='alex', reduction='mean', normalize=False).to(device)
    vif_tensor = VisualInformationFidelity(sigma_n_sq=(2.0/255.0)**2)
    dists_tensor = DISTS()
    # # calculate DISTS between X, Y (a batch of RGB images, data range: 0~1)
    # # X: (N,C,H,W)
    # # Y: (N,C,H,W)
    # dists_value = D(X, Y)
    # # set 'require_grad=True, batch_average=True' to get a scalar value as loss.
    # dists_loss = D(X, Y, require_grad=True, batch_average=True)
    # dists_loss.backward()

    with torch.no_grad():
        psnr_all = []
        ssim_all = []
        lpips_all = []
        t_test = tqdm.tqdm(test_loader)
        for (inputs, scene_name_file) in t_test:
            inputs = inputs.to(device)  # N(C+1)HW
            scene_name = scene_name_file[0].split(".")[0]
            outputs_r, _ = model_r(inputs[:, (0, 3), ...])  # N1HW, ND1HW, N1HW, N1HW
            outputs_g, _ = model_g(inputs[:, (1, 3), ...])  # N1HW, ND1HW, N1HW, N1HW
            outputs_b, _ = model_b(inputs[:, (2, 3), ...])  # N1HW, ND1HW, N1HW, N1HW
            focal_stack_r = model_refer_r(inputs[:, (0, 3), ...])[:, model_r.fs_index.tolist(), None, ...]  # N1HW, ND1HW, N1HW, N1HW
            focal_stack_g = model_refer_g(inputs[:, (1, 3), ...])[:, model_g.fs_index.tolist(), None, ...]  # N1HW, ND1HW, N1HW, N1HW
            focal_stack_b = model_refer_b(inputs[:, (2, 3), ...])[:, model_b.fs_index.tolist(), None, ...]  # N1HW, ND1HW, N1HW, N1HW

            # Reconstructions
            rec_r = model_r.holo2focalstack_poh(outputs_r)  # ND1HW
            rec_g = model_g.holo2focalstack_poh(outputs_g)  # ND1HW
            rec_b = model_b.holo2focalstack_poh(outputs_b)  # ND1HW
            rec = torch.concat([rec_r, rec_g, rec_b], dim=2)  # ND3HW
            outputs = torch.concat([outputs_r, outputs_g, outputs_b], dim=1)
            focal_stack = torch.concat([focal_stack_r, focal_stack_g, focal_stack_b], dim=2)  # ND3HW

            # Loss
            loss, test_psnr_intensity = psnr_log_l2_test(rec.to(torch.float32), focal_stack, criterion,
                                                          sample_fraction=1)

            # Logging
            if enable_wandb:
                wandb.log({f"All-in-focus image": wandb.Image(toSave(inputs[0, :3, ...].permute(1, 2, 0).detach())), "step": step_test})
                wandb.log({f"Depth Map": wandb.Image(toSave(inputs[0, 3, ...].detach())), "step": step_test})
                wandb.log({"Phase-only hologram": wandb.Image(toSave((outputs%(2*torch.pi)/(2*torch.pi))[0, ...].permute(1, 2, 0))), "step": step_test})
                wandb.log({"Deepfocus focal stack": wandb.Video(toSave(focal_stack[0, ...]), fps=8, format="mp4"), "step": step_test})
                wandb.log({"Reconstructed Focal Video": wandb.Video(toSave(rec[0, ...]), fps=8, format="mp4"), "step": step_test})
                wandb.log({"Test PSNR": test_psnr_intensity, "step": step_test})

            rec_dir = f"../results/PSNR_SSIM_Qua/THV1_dataset/rec_images/{net_name}_d0.002/{scene_name}/"
            hologram_dir = f"../results/PSNR_SSIM_Qua/THV1_dataset/holograms/{net_name}_d0.002/"
            if not os.path.exists(hologram_dir):
                os.makedirs(hologram_dir)
            if not os.path.exists(rec_dir):
                os.makedirs(rec_dir)

            psnr_scene, ssim_scene, lpips_scene = [], [], []
            for fs_i in range(rec.shape[1]):
                psnr_i = psnr_tensor(focal_stack[:, fs_i, ...], rec[:, fs_i, ...])
                ssim_i = ssim_tensor(focal_stack[:, fs_i, ...], rec[:, fs_i, ...])
                lpips_i = lpips_tensor(focal_stack[:, fs_i, ...], rec[:, fs_i, ...])

                psnr_scene.append(psnr_i.item())
                ssim_scene.append(ssim_i.item())
                lpips_scene.append(lpips_i.item())

                cv2.imwrite(os.path.join(rec_dir, f"df_{fs_i}.png"),
                            toSave(focal_stack[0, fs_i, ...].permute(1, 2, 0))[..., ::-1])  # deepfocus focal stack (scene_fi)
                cv2.imwrite(os.path.join(rec_dir, f"{fs_i}_({psnr_i:.3f}_{ssim_i:.3f}).png"),
                            toSave(rec[0, fs_i, ...].permute(1, 2, 0).detach())[..., ::-1]) # rec focal stack (scene_fi_(psnr,ssim))
            t_test.set_postfix(psnr=np.mean(psnr_scene), ssim=np.mean(ssim_scene))
            psnr_all.append(np.mean(psnr_scene)), ssim_all.append(np.mean(ssim_scene)), lpips_all.append(np.mean(lpips_scene))
            cv2.imwrite(os.path.join(hologram_dir, f"{scene_name}_({np.mean(psnr_scene):.3f}_{np.mean(ssim_scene):.3f}).png"),
                        toSave((outputs % (2 * torch.pi) / (2 * torch.pi))[0, ...].permute(1, 2, 0))[..., ::-1])    # hologram (scene_(psnr,ssim)))

            imageio.mimsave(os.path.join(rec_dir, f"({np.mean(psnr_scene):.3f}_{np.mean(ssim_scene):.3f}).mp4"),
                            [toSave(rec[0, i, ...].permute(1, 2, 0)) for i in range(rec.shape[1])], fps=8)  # rec focal stack video (scene_(psnr_scene, ssim).mp4)

            step_test += 1

        print(f"PSNR: {np.mean(psnr_all):.2f}, SSIM: {np.mean(ssim_all):.3f}, LPIPS: {np.mean(lpips_all):.3f}")

# select GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1'
device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
enable_wandb = False

# select data
data_path_train = '../data'
data_path_test = '../singledata'  # robot

# net_name = "YNet+SingleColor"
net_name = "YNet+SingleColor_wo_EC"
# net_name = "YNet+SingleColor_wo_EC_inte(2)"
# net_name = "YNet+SingleColor_wo_EC_inte(4)"
# net_name = "UNet+SingleColor"
# net_name = "UNet+SingleColor_w_EC"
# net_name = "E2E_UNet"

net_name_refer = "YNet+SingleColor_wo_EC"

# save data directories
checkpoint_dir_r = f"../checkpoint/{net_name}/r"
checkpoint_dir_g = f"../checkpoint/{net_name}/g"
checkpoint_dir_b = f"../checkpoint/{net_name}/b"
checkpoint_dir_refer_r = f"../checkpoint/{net_name_refer}/r"
checkpoint_dir_refer_g = f"../checkpoint/{net_name_refer}/g"
checkpoint_dir_refer_b = f"../checkpoint/{net_name_refer}/b"
checkpoint_deepfocus_dir = f"../checkpoint"

N = 8  # number of images in each input focal stack
N_mid = N // 2 - 1
film_len_dist = 0.017  # distance between camera film plane and camera lens plane
depth = np.linspace(start=.003 + .002, stop=-.003 + .002, num=N, dtype=np.float32)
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

if enable_wandb:
    # start a new wandb run to track this script
    wandb.init(
        # set the wandb project where this run will be logged
        project="deepfocus-test",

        # track hyperparameters and run metadata
        config={
            "None": None,
        }
    )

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
                                       linear_convolution=True,
                                       back_and_forth=True)
propagator_g = Angular_Spectrum_Method(wave_length=wavelength_g,
                                       slm_resolution=(H_test, W_test),  #  (row, column)
                                       pixel_pitch=pixel_pitch,
                                       gpu_id=device,
                                       linear_convolution=True,
                                       back_and_forth=True)
propagator_b = Angular_Spectrum_Method(wave_length=wavelength_b,
                                       slm_resolution=(H_test, W_test),  #  (row, column)
                                       pixel_pitch=pixel_pitch,
                                       gpu_id=device,
                                       linear_convolution=True,
                                       back_and_forth=True)

model_r = RenderHolo(propagator=propagator_r, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N_mid, color="r").to(device)
model_g = RenderHolo(propagator=propagator_g, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N_mid, color="g").to(device)
model_b = RenderHolo(propagator=propagator_b, depth=depth, fs_index=fs_index, net_name=net_name, N_mid=N_mid, color="b").to(device)
model_r.load_state_dict(torch.load(os.path.join(checkpoint_dir_r, 'model_holo_best_d0.002.pth'), weights_only=False, map_location=device))
model_g.load_state_dict(torch.load(os.path.join(checkpoint_dir_g, 'model_holo_best_d0.002.pth'), weights_only=False, map_location=device))
model_b.load_state_dict(torch.load(os.path.join(checkpoint_dir_b, 'model_holo_best_d0.002.pth'), weights_only=False, map_location=device))
if "inte(2)" in net_name:
    model_r.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(2)_best.pth'), map=device)
    model_g.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(2)_best.pth'), map=device)
    model_b.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(2)_best.pth'), map=device)
elif "inte(4)" in net_name:
    model_r.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(4)_best.pth'),
                                   map=device)
    model_g.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(4)_best.pth'),
                                   map=device)
    model_b.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(4)_best.pth'),
                                   map=device)
else:
    model_r.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), map=device)
    model_g.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), map=device)
    model_b.loadandFreezeDeepFocus(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), map=device)

model_refer_r = RenderHolo(propagator=propagator_r, depth=depth, fs_index=fs_index, net_name=net_name_refer, N_mid=N_mid, color="r").to(device).DeepFocus
model_refer_g = model_refer_r
model_refer_b = model_refer_r
if "inte(2)" in net_name_refer:
    model_refer_r.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(2)_best.pth'), weights_only=False, map_location=device))
    model_refer_g.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(2)_best.pth'), weights_only=False, map_location=device))
    model_refer_b.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(2)_best.pth'), weights_only=False, map_location=device))
elif "inte(4)" in net_name_refer:
    model_refer_r.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(4)_best.pth'), weights_only=False, map_location=device))
    model_refer_g.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(4)_best.pth'), weights_only=False, map_location=device))
    model_refer_b.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus_eval_inte(4)_best.pth'), weights_only=False, map_location=device))
else:
    model_refer_r.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), weights_only=False, map_location=device))
    model_refer_g.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), weights_only=False, map_location=device))
    model_refer_b.load_state_dict(torch.load(os.path.join(checkpoint_deepfocus_dir, 'model_deepfocus.pth'), weights_only=False, map_location=device))

criterion = nn.MSELoss()
transform = None
test_dataset = dataset_th_preload("../THv1/test_384/img",
                              ".././THv1/test_384/depth",
                              H_train, W_train,
                              depthScale, diopterScale,
                              transform=transform, color_channel=color)

test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=8)

# Train or test the model
eval_model(model_r, model_g, model_b, model_refer_r, model_refer_g, model_refer_b, test_loader)

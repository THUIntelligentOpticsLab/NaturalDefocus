# dataset_holo.py
import numpy as np
import os
import random
import sys
sys.path.append('../../')

from util import resize_crop

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import torch
from matplotlib import pyplot as plt
from torchvision.transforms import v2
import torchvision
from abc import ABC
# Ensure project root is on sys.path for importing shape generators
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if root_dir not in sys.path:
    sys.path.append(root_dir)
from generate_shapes import random_closed_polygon, catmull_rom_closed


def normalize_rgb_exr(im):
    im = np.power(abs(np.asarray(im)), 1 / 2.2)  # b-g-r
    im = np.flip(im, axis=2)  # r-g-b
    im_max = np.amax(im)
    im_min = 0
    im = (im - im_min) / (im_max - im_min)  # normalize
    return im, im_max, im_min


def rescale_rgb_exr(im, im_max, im_min):
    im = np.power(abs(np.asarray(im)), 1 / 2.2)  # b-g-r
    im = np.flip(im, axis=2)  # r-g-b
    im = (im - im_min) / (im_max - im_min)
    return im


def rescale_depth_exr(im, depthScale):
    im = im / depthScale
    return im


# def resize_crop(img, resize_fuc, position, data_format="nchw"):
#     img = resize_fuc(img)
#     img = crop(img, data_format, (1024, 1920), position)
#     return img


import numpy as np
import torch
from torch.utils.data import Dataset


def loadData(data_path, N, H, W, imH, imW, dp_focal,
             fov, D, startSceneIDX, endSceneIDX, numEvalScenes,
             numChannels, depthScale, diopterScale, LOAD_FS, LOAD_RGBD):
    print("preprocessing data...")

    numScenes = 0
    validSceneIdxList = []
    for s in range(startSceneIDX, endSceneIDX + 1):
        if os.path.exists("%s/seed%04d/" % (data_path, s)):
            validSceneIdxList.append(s)
            numScenes += 1

    print("found %d valid scenes" % numScenes)
    if numScenes == 0:
        input("error: please correct data path!")

    patch_shift = np.int32(np.floor(W / 2))
    num_patch_per_row = np.int32(np.floor((imW - W) / patch_shift + 1))
    num_patch_per_col = np.int32(np.floor((imH - H) / patch_shift + 1))
    num_patch_per_img = num_patch_per_row * num_patch_per_col
    numSamples = numScenes * num_patch_per_img * numChannels  # number of sample patches

    numTrainSamples = (numScenes - numEvalScenes) * num_patch_per_img * numChannels  # number of samples for training
    numEvalSamples = numSamples - numTrainSamples  # number of samples for validation during training

    focal_stack = torch.zeros((numSamples, H, W, N), dtype=torch.float32)
    cleanRGB = torch.zeros((numSamples, H, W), dtype=torch.float32)
    depth = torch.zeros((numSamples, H, W), dtype=torch.float32)
    diopter = torch.zeros((numSamples, H, W), dtype=torch.float32)

    for s, v in enumerate(validSceneIdxList):
        if LOAD_RGBD:
            im = cv2.imread("%s/seed%04d/%d/clean_pass_rgb.exr" % (data_path, v, imW), -1)  # C=4, alpha_axis = 3
            im, im_max, im_min = normalize_rgb_exr(im)
            for row in range(num_patch_per_row):
                for col in range(num_patch_per_col):
                    patch = im[row * patch_shift:row * patch_shift + H, col * patch_shift:col * patch_shift + W,
                            :numChannels]
                    idx_patch = row * num_patch_per_col + col
                    for c in range(numChannels):
                        idx = s * num_patch_per_img * numChannels + idx_patch * numChannels + c
                        cleanRGB[idx, :, :] = torch.from_numpy(patch[:, :, c])

            im = cv2.imread("%s/seed%04d/%d/clean_pass_depth_rgb.exr" % (data_path, v, imW), -1)

            im = rescale_depth_exr(im, depthScale)
            for row in range(num_patch_per_row):
                for col in range(num_patch_per_col):
                    patch = im[row * patch_shift:row * patch_shift + H, col * patch_shift:col * patch_shift + W, :]
                    idx_patch = row * num_patch_per_col + col
                    for c in range(numChannels):
                        idx = s * num_patch_per_img * numChannels + idx_patch * numChannels + c
                        depth[idx, :, :] = torch.from_numpy(patch[:, :, 0])
                        diopter[idx, :, :] = 1 / (depthScale * depth[idx, :, :]) / diopterScale

        if LOAD_FS:
            for i, focal in enumerate(dp_focal):
                im = cv2.imread("%s/seed%04d/%d/frame%04d.exr" % (data_path, v, imW, i), -1)
                im = rescale_rgb_exr(im, im_max, im_min)
                for row in range(num_patch_per_row):
                    for col in range(num_patch_per_col):
                        patch = im[row * patch_shift:row * patch_shift + H, col * patch_shift:col * patch_shift + W,
                                :numChannels]
                        idx_patch = row * num_patch_per_col + col
                        for c in range(numChannels):
                            idx = s * num_patch_per_img * numChannels + idx_patch * numChannels + c
                            focal_stack[idx, :, :, i] = torch.from_numpy(patch[:, :, c])

    print("data imported")
    return focal_stack, dp_focal, numScenes, numTrainSamples, numEvalSamples, cleanRGB, depth, diopter, validSceneIdxList


class dataset_exr(Dataset):
    def __init__(self, data_path, fs_index, H, W, H_org, W_org,
                 startSceneIDX, endSceneIDX, depthScale, diopterScale, load_fs=True,
                 transform=None, color_channel="rgb", return_scene=False):
        self.data_path = data_path
        self.fs_index = fs_index
        self.N = len(fs_index)
        self.H = H
        self.W = W
        self.H_org = H_org
        self.W_org = W_org
        self.load_fs = load_fs
        self.startSceneIDX = startSceneIDX
        self.endSceneIDX = endSceneIDX
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.resize_f = v2.Resize((self.H, self.W), interpolation=v2.InterpolationMode.BILINEAR)
        # self.resize_f = v2.Resize((1920, 1920), interpolation=v2.InterpolationMode.BILINEAR)
        self.transform = transform
        self.return_scene = return_scene

        color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
        self.color_channel = color_index_dic[color_channel.lower()]

        self.validSceneIdxList = [s for s in range(startSceneIDX, endSceneIDX + 1) if
                                  os.path.exists(f"{data_path}/seed{s:04d}/")]
        self.numScenes = len(self.validSceneIdxList)

        if self.numScenes == 0:
            raise ValueError("Error: please correct data path!")

        self.numSamples = self.numScenes

    def __len__(self):
        return self.numSamples

    def __getitem__(self, idx):
        scene_num = self.validSceneIdxList[idx]

        rgb_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/clean_pass_rgb.exr"
        depth_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/clean_pass_depth_rgb.exr"
        assert os.path.exists(rgb_path)
        assert os.path.exists(depth_path)

        # Process rgb image
        im = cv2.imread(rgb_path, -1)[..., :3]
        im, im_max, im_min = normalize_rgb_exr(im)  # bgr to rgb & norm

        if self.color_channel in [0, 1, 2]:  # single color vs. full color
            im = im[:, :, self.color_channel, None]  # HW1
        else:
            im = im[:, :, self.color_channel]  # HW3

        cleanRGB = torch.from_numpy(im).permute(2, 0, 1)  # CHW, numpy to tensor
        # position = "C"
        # cleanRGB = resize_crop(cleanRGB, self.resize_f, position=position, data_format="CHW")
        cleanRGB = self.resize_f(cleanRGB)

        # Process depth
        im = cv2.imread(depth_path, -1)[..., 0]  # HW
        im = np.clip(im, 0, self.depthScale)
        im = rescale_depth_exr(im, self.depthScale)

        depth = torch.from_numpy(im)[None, ...]  # 1HW, numpy to tensor
        # depth = resize_crop(depth, self.resize_f, position=position, data_format="CHW")
        depth = self.resize_f(depth)
        diopter = 1 / (self.depthScale * depth) / self.diopterScale

        img_depth = torch.concatenate([cleanRGB, diopter], dim=0)  # (C+1)HW

        if self.load_fs:
            focal_stack = []
            for i in self.fs_index:
                frame_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/frame{i:04d}.exr"

                if os.path.exists(frame_path):
                    im = cv2.imread(frame_path, -1)[..., :3]
                    im = rescale_rgb_exr(im, im_max, im_min)  # bgr to rgb & norm

                    if self.color_channel in [0, 1, 2]:
                        # single color vs. full color
                        patch = im[:, :, self.color_channel, None]
                    else:
                        patch = im[:, :, self.color_channel]

                    focal_stack.append(torch.from_numpy(patch).permute(2, 0, 1))  # CHW, numpy to tensor
            focal_stack = torch.stack(focal_stack, dim=0)
            # focal_stack = resize_crop(focal_stack, self.resize_f, position=position, data_format="CHW")
            focal_stack = self.resize_f(focal_stack)

            if self.transform:
                if torch.rand(1) > 0.5:
                    img_depth = torchvision.transforms.v2.functional.horizontal_flip(img_depth)
                    focal_stack = torchvision.transforms.v2.functional.horizontal_flip(focal_stack)

                if torch.rand(1) > 0.5:
                    img_depth = torchvision.transforms.v2.functional.vertical_flip(img_depth)
                    focal_stack = torchvision.transforms.v2.functional.vertical_flip(focal_stack)

            # Convert to CHW format
            if not self.return_scene: return img_depth, focal_stack  # (C+1)HW, DCHW
            else: return img_depth, focal_stack, f"seed{scene_num:04d}"  # (C+1)HW
        else:
            if not self.return_scene: return img_depth
            else: return img_depth, f"seed{scene_num:04d}"  # (C+1)HW

    def __showexample__(self, idx):
        if self.load_fs:
            front_img_depth, front_focal_stack, back_img_depth, back_focal_stack = self.__getitem__(idx)
            img_depth = front_img_depth.numpy()
            focal_stack = front_focal_stack.numpy()
            img, depth = img_depth[0, ...], img_depth[1, ...]
            plt.imshow(img, cmap='gray')
            plt.show()

            plt.imshow(depth, cmap='gray')
            plt.show()

            plt.imshow(focal_stack[0, ...], cmap='gray')
            plt.show()
        else:
            front_img_depth, back_img_depth = self.__getitem__(idx)
            img_depth = front_img_depth.numpy()
            img, depth = img_depth[0, ...], img_depth[1, ...]
            plt.imshow(img, cmap='gray')
            plt.show()

            plt.imshow(depth, cmap='gray')
            plt.show()

class dataset_exr_preload(Dataset):
    def __init__(self, data_path, fs_index, H, W, H_org, W_org,
                 startSceneIDX, endSceneIDX, depthScale, diopterScale, load_fs=True,
                 transform=None, color_channel="rgb", return_scene=False):
        self.data_path = data_path
        self.fs_index = fs_index
        self.N = len(fs_index)
        self.H = H
        self.W = W
        self.H_org = H_org
        self.W_org = W_org
        self.load_fs = load_fs
        self.startSceneIDX = startSceneIDX
        self.endSceneIDX = endSceneIDX
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.resize_f = v2.Resize((self.H, self.W), interpolation=v2.InterpolationMode.BILINEAR)
        # self.resize_f = v2.Resize((1920, 1920), interpolation=v2.InterpolationMode.BILINEAR)
        self.transform = transform
        self.return_scene = return_scene

        color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
        self.color_channel = color_index_dic[color_channel.lower()]

        self.validSceneIdxList = [s for s in range(startSceneIDX, endSceneIDX + 1) if
                                  os.path.exists(f"{data_path}/seed{s:04d}/")]
        self.numScenes = len(self.validSceneIdxList)

        if self.numScenes == 0:
            raise ValueError("Error: please correct data path!")

        self.numSamples = self.numScenes

        self.img_depth_list = []
        self.focal_stack_list = []
        for scene_num in self.validSceneIdxList:
            print(f"Loading scene {scene_num:04d}...")
            rgb_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/clean_pass_rgb.exr"
            depth_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/clean_pass_depth_rgb.exr"
            assert os.path.exists(rgb_path)
            assert os.path.exists(depth_path)

            # Process rgb image
            im = cv2.imread(rgb_path, -1)[..., :3]
            im, im_max, im_min = normalize_rgb_exr(im)  # bgr to rgb & norm

            if self.color_channel in [0, 1, 2]:  # single color vs. full color
                im = im[:, :, self.color_channel, None]  # HW1
            else:
                im = im[:, :, self.color_channel]  # HW3

            cleanRGB = torch.from_numpy(im).permute(2, 0, 1)  # CHW, numpy to tensor
            # position = "C"
            # cleanRGB = resize_crop(cleanRGB, self.resize_f, position=position, data_format="CHW")
            cleanRGB = self.resize_f(cleanRGB)

            # Process depth
            im = cv2.imread(depth_path, -1)[..., 0]  # HW
            im = np.clip(im, 0, self.depthScale)
            im = rescale_depth_exr(im, self.depthScale)

            depth = torch.from_numpy(im)[None, ...]  # 1HW, numpy to tensor
            # depth = resize_crop(depth, self.resize_f, position=position, data_format="CHW")
            depth = self.resize_f(depth)
            diopter = 1 / (self.depthScale * depth) / self.diopterScale

            self.img_depth_list.append(torch.concatenate([cleanRGB, diopter], dim=0))    # (C+1)HW

            if self.load_fs:
                focal_stack = []
                for i in self.fs_index:
                    frame_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/frame{i:04d}.exr"

                    if os.path.exists(frame_path):
                        im = cv2.imread(frame_path, -1)[..., :3]
                        im = rescale_rgb_exr(im, im_max, im_min)  # bgr to rgb & norm

                        if self.color_channel in [0, 1, 2]:
                            # single color vs. full color
                            patch = im[:, :, self.color_channel, None]
                        else:
                            patch = im[:, :, self.color_channel]

                        focal_stack.append(torch.from_numpy(patch).permute(2, 0, 1))  # CHW, numpy to tensor
                focal_stack = torch.stack(focal_stack, dim=0)
                # focal_stack = resize_crop(focal_stack, self.resize_f, position=position, data_format="CHW")
                focal_stack = self.resize_f(focal_stack)
                self.focal_stack_list.append(focal_stack)


    def __len__(self):
        return self.numSamples

    def __getitem__(self, idx):
        scene_num = self.validSceneIdxList[idx]
        img_depth = self.img_depth_list[idx]  # (C+1)HW
        if self.transform:
            if torch.rand(1) > 0.5:
                img_depth = torchvision.transforms.v2.functional.horizontal_flip(img_depth)
            if torch.rand(1) > 0.5:
                img_depth = torchvision.transforms.v2.functional.vertical_flip(img_depth)

        if self.load_fs:
            focal_stack = self.focal_stack_list[idx]
            if self.transform:
                if torch.rand(1) > 0.5:
                    focal_stack = torchvision.transforms.v2.functional.horizontal_flip(focal_stack)
                if torch.rand(1) > 0.5:
                    focal_stack = torchvision.transforms.v2.functional.vertical_flip(focal_stack)
            # Convert to CHW format
            if not self.return_scene: return img_depth, focal_stack  # (C+1)HW, DCHW
            else: return img_depth, focal_stack, f"seed{scene_num:04d}"  # (C+1)HW
        else:
            if not self.return_scene: return img_depth
            else: return img_depth, f"seed{scene_num:04d}"  # (C+1)HW

    def __showexample__(self, idx):
        if self.load_fs:
            front_img_depth, front_focal_stack, back_img_depth, back_focal_stack = self.__getitem__(idx)
            img_depth = front_img_depth.numpy()
            focal_stack = front_focal_stack.numpy()
            img, depth = img_depth[0, ...], img_depth[1, ...]
            plt.imshow(img, cmap='gray')
            plt.show()

            plt.imshow(depth, cmap='gray')
            plt.show()

            plt.imshow(focal_stack[0, ...], cmap='gray')
            plt.show()
        else:
            front_img_depth, back_img_depth = self.__getitem__(idx)
            img_depth = front_img_depth.numpy()
            img, depth = img_depth[0, ...], img_depth[1, ...]
            plt.imshow(img, cmap='gray')
            plt.show()

            plt.imshow(depth, cmap='gray')
            plt.show()

class dataset_exr_trans_preload(Dataset):
    def __init__(self, data_path, fs_index, H, W, H_org, W_org,
                 startSceneIDX, endSceneIDX, depthScale, diopterScale, load_fs=True,
                 transform=None, color_channel="rgb", return_scene=False,
                 front_glass=True,
                 glass_alpha_range=(0.4, 0.6),
                 glass_axis_scale_range=((0.7, 0.7), (2.0, 2.0)),
                 glass_margin_px=0,
                 glass_tint_color=(230/255., 216/255., 173/255.),  # mild blue-ish tint for RGB; for single-channel uses mean
                 seed=None):
        self.data_path = data_path
        self.fs_index = fs_index
        self.N = len(fs_index)
        self.H = H
        self.W = W
        self.H_org = H_org
        self.W_org = W_org
        self.load_fs = load_fs
        self.startSceneIDX = startSceneIDX
        self.endSceneIDX = endSceneIDX
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.resize_f = v2.Resize((self.H, self.W), interpolation=v2.InterpolationMode.BILINEAR)
        self.transform = transform
        self.return_scene = return_scene
        # Front glass config + range validation
        self.front_glass = front_glass
        # Validate alpha range
        a_min, a_max = glass_alpha_range
        if a_max <= a_min:
            a_max = a_min + 1e-6
        self.glass_alpha_range = (float(a_min), float(a_max))
        # Validate axis scale ranges per axis: ensure max > min
        (sx_min, sy_min), (sx_max, sy_max) = glass_axis_scale_range
        sx_min, sx_max = (min(sx_min, sx_max), max(sx_min, sx_max))
        sy_min, sy_max = (min(sy_min, sy_max), max(sy_min, sy_max))
        if sx_max <= sx_min: sx_max = sx_min + 1e-6
        if sy_max <= sy_min: sy_max = sy_min + 1e-6
        self.glass_axis_scale_range = ((float(sx_min), float(sy_min)), (float(sx_max), float(sy_max)))
        self.glass_margin_px = int(glass_margin_px)
        self.glass_tint_color = tuple(glass_tint_color)
        self.rng = np.random.default_rng(seed)

        color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
        self.color_channel = color_index_dic[color_channel.lower()]

        self.validSceneIdxList = [s for s in range(startSceneIDX, endSceneIDX + 1) if
                                  os.path.exists(f"{data_path}/seed{s:04d}/")]
        self.numScenes = len(self.validSceneIdxList)

        if self.numScenes == 0:
            raise ValueError("Error: please correct data path!")

        self.numSamples = self.numScenes

        self.img_depth_list = []
        self.focal_stack_list = []
        for scene_num in self.validSceneIdxList:
            print("Loading scene {}".format(scene_num))
            rgb_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/clean_pass_rgb.exr"
            depth_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/clean_pass_depth_rgb.exr"
            assert os.path.exists(rgb_path)
            assert os.path.exists(depth_path)

            # Process rgb image
            im = cv2.imread(rgb_path, -1)[..., :3]
            im, im_max, im_min = normalize_rgb_exr(im)  # bgr to rgb & norm

            if self.color_channel in [0, 1, 2]:  # single color vs. full color
                im = im[:, :, self.color_channel, None]  # HW1
            else:
                im = im[:, :, self.color_channel]  # HW3

            cleanRGB = torch.from_numpy(im).permute(2, 0, 1)  # CHW, numpy to tensor
            # position = "C"
            # cleanRGB = resize_crop(cleanRGB, self.resize_f, position=position, data_format="CHW")
            cleanRGB = self.resize_f(cleanRGB)

            # Process depth
            im = cv2.imread(depth_path, -1)[..., 0]  # HW
            im = np.clip(im, 0, self.depthScale)
            im = rescale_depth_exr(im, self.depthScale)

            depth = torch.from_numpy(im)[None, ...]  # 1HW, numpy to tensor
            # depth = resize_crop(depth, self.resize_f, position=position, data_format="CHW")
            depth = self.resize_f(depth)
            diopter = 1 / (self.depthScale * depth) / self.diopterScale

            img_depth = torch.concatenate([cleanRGB, diopter], dim=0)  # (C+1)HW
            # Always preload img_depth (RGBD) for faster access
            self.img_depth_list.append(img_depth)
            if self.load_fs:
                focal_stack = []
                for i in self.fs_index:
                    frame_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/frame{i:04d}.exr"

                    if os.path.exists(frame_path):
                        im = cv2.imread(frame_path, -1)[..., :3]
                        im = rescale_rgb_exr(im, im_max, im_min)  # bgr to rgb & norm

                        if self.color_channel in [0, 1, 2]:
                            # single color vs. full color
                            patch = im[:, :, self.color_channel, None]
                        else:
                            patch = im[:, :, self.color_channel]

                        focal_stack.append(torch.from_numpy(patch).permute(2, 0, 1))  # CHW, numpy to tensor
                focal_stack = torch.stack(focal_stack, dim=0)   # 40 CHW
                # focal_stack = resize_crop(focal_stack, self.resize_f, position=position, data_format="CHW")
                focal_stack = self.resize_f(focal_stack)

                # Remove random flips from __init__; apply per-epoch in __getitem__
                self.focal_stack_list.append(focal_stack)

        # Pregenerate glass masks and alphas for fast sampling in __getitem__
        self.glass_pool_size = 5 * self.numSamples
        self.glass_mask_pool = []
        self.glass_alpha_pool = []
        a_min, a_max = self.glass_alpha_range
        for _ in range(self.glass_pool_size):
            mask = self._generate_glass_mask(self.H, self.W).to(torch.float32)  # HxW in [0,1]
            # Ensure alpha sampled within valid range
            alpha = float(self.rng.uniform(a_min, a_max))
            self.glass_mask_pool.append(mask)
            self.glass_alpha_pool.append(alpha)


    def __len__(self):
        return self.numSamples

    # Helper: generate binary glass mask (H, W) using random closed curve
    def _generate_glass_mask(self, H, W):
        # Random ellipse-like scaling
        (sx_min, sy_min), (sx_max, sy_max) = self.glass_axis_scale_range
        sx = self.rng.uniform(sx_min, sx_max)
        sy = self.rng.uniform(sy_min, sy_max)
        # Random polygon and smoothing
        poly = random_closed_polygon(
            num_vertices=int(self.rng.integers(50, 70)),
            base_radius=1.0,
            noise=float(self.rng.uniform(1.0, 1.4)),
            smooth_radius=int(self.rng.integers(3, 5)),
            seed=int(self.rng.integers(0, 1_000_000)),
            axis_scale=(sx, sy)
        )
        curve = catmull_rom_closed(poly, samples_per_segment=20)

        # Fit shape into image with margin, place off-center
        margin = self.glass_margin_px
        img_w, img_h = W, H
        pts = curve.astype(np.float32)
        min_xy = pts.min(axis=0)
        max_xy = pts.max(axis=0)
        center_pts = (min_xy + max_xy) / 2.0
        wh = (max_xy - min_xy)
        wh[wh == 0] = 1e-6

        scale = min((img_w - 2 * margin) / wh[0], (img_h - 2 * margin) / wh[1])
        pts_centered = pts - center_pts
        half_w = wh[0] * scale / 2.0
        half_h = wh[1] * scale / 2.0
        x_min = margin + half_w
        x_max = img_w - margin - half_w
        y_min = margin + half_h
        y_max = img_h - margin - half_h
        assert x_min <= x_max and y_min <= y_max
        if np.isclose(x_min, x_max):
            x_min = x_max
        if np.isclose(y_min, y_max):
            y_min = y_max
        target_x = float(self.rng.uniform(x_min, x_max))
        target_y = float(self.rng.uniform(y_min, y_max))

        px = pts_centered[:, 0] * scale + target_x
        py = -pts_centered[:, 1] * scale + target_y
        contour = np.round(np.column_stack([px, py])).astype(np.int32).reshape(-1, 1, 2)

        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.fillPoly(mask, [contour], 255)
        return torch.from_numpy(mask).to(torch.float32) / 255.0  # HxW in [0,1]

    def __getitem__(self, idx):
        scene_num = self.validSceneIdxList[idx]
        base_img_depth = self.img_depth_list[idx]

        # RGBD-only mode
        front_img_depth = base_img_depth.clone()
        back_img_depth = base_img_depth.clone()

        # Per-epoch augmentation: apply consistently to both
        if self.transform:
            if torch.rand(1) > 0.5:
                front_img_depth = torch.flip(front_img_depth, dims=[-1])
                back_img_depth = torch.flip(back_img_depth, dims=[-1])
            if torch.rand(1) > 0.5:
                front_img_depth = torch.flip(front_img_depth, dims=[-2])
                back_img_depth = torch.flip(back_img_depth, dims=[-2])

        alpha_value = 0.0
        # Front glass overlay
        if self.front_glass:
            # Pick a pre-generated shape and alpha
            shape_idx = int(self.rng.integers(0, len(self.glass_mask_pool)))
            mask = self.glass_mask_pool[shape_idx]
            alpha_value = float(self.glass_alpha_pool[shape_idx])

            C = front_img_depth.shape[0] - 1
            rgb = front_img_depth[:C, ...]
            diopter = front_img_depth[C, ...]
            eps = 1e-6
            depth_norm = 1.0 / (self.depthScale * self.diopterScale * torch.clamp(diopter, min=eps))
            # Use nearest (minimum) occluded depth; glass must be in front
            occ_depth = depth_norm[mask > 0.5]
            min_occ = float(torch.min(occ_depth).item()) if occ_depth.numel() > 0 else float(torch.min(depth_norm).item())
            # Sample glass depth strictly closer than occluded scene
            slack = 0.05
            lower = 1e-6
            upper = max(lower + 1e-6, min_occ - slack)
            glass_depth_norm = float(self.rng.uniform(lower, upper))
            glass_diopter = 1.0 / (self.depthScale * glass_depth_norm) / self.diopterScale

            if C == 3:
                tint = torch.tensor(self.glass_tint_color, dtype=rgb.dtype, device=rgb.device)[:, None, None]
            else:
                tint_val = float(self.glass_tint_color[self.color_channel])
                tint = torch.tensor([tint_val], dtype=rgb.dtype, device=rgb.device)[:, None, None]

            m = mask[None, ...]
            rgb = rgb * (1.0 - alpha_value * m) + tint * (alpha_value * m)
            diopter_updated = diopter * (1.0 - mask) + (glass_diopter * mask)
            front_img_depth = torch.cat([rgb, diopter_updated[None, ...]], dim=0)

            # cv2.imwrite("tmp1.png", front_img_depth[0, ].numpy()*255)
            # cv2.imwrite("tmp2.png", front_img_depth[1, ].numpy()*255)
            # cv2.imwrite("tmp3.png", back_img_depth[0, ].numpy()*255)
            # cv2.imwrite("tmp4.png", back_img_depth[1, ].numpy()*255)
        if not self.return_scene:
            return front_img_depth, back_img_depth, torch.tensor(alpha_value, dtype=torch.float32)
        else:
            return front_img_depth, back_img_depth, torch.tensor(alpha_value, dtype=torch.float32), f"seed{scene_num:04d}"

    def __showexample__(self, idx):
        img_depth, focal_stack = self.__getitem__(idx)
        img_depth, focal_stack = img_depth.numpy(), focal_stack.numpy()
        img, depth = img_depth[0, ...], img_depth[1, ...]
        plt.imshow(img, cmap='gray')
        plt.show()

        plt.imshow(depth, cmap='gray')
        plt.show()

        plt.imshow(focal_stack[10, ...], cmap='gray')
        plt.show()

class dataset_png(Dataset):
    def __init__(self, rgb_dir, depth_dir, H, W, depthScale, diopterScale, transform=None, color_channel="rgb"):
        self.rgb_dir = rgb_dir
        self.depth_dir = depth_dir
        self.H, self.W = H, W
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.resize_crop = resize_crop
        self.resize_f = v2.Resize((self.H, self.W), interpolation=v2.InterpolationMode.BILINEAR)
        self.transform = transform
        color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
        self.color_channel = color_index_dic[color_channel.lower()]
        self.name_list = os.listdir(rgb_dir)
        self.num_samples = len(os.listdir(rgb_dir))

        assert os.listdir(rgb_dir) == os.listdir(depth_dir)
        assert os.path.exists(rgb_dir)
        assert os.path.exists(depth_dir)
        assert len(os.listdir(rgb_dir)) == len(os.listdir(depth_dir))
        assert self.num_samples > 0

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        name = self.name_list[idx]

        rgb_path = os.path.join(self.rgb_dir, name)
        depth_path = os.path.join(self.depth_dir, name)
        assert os.path.exists(rgb_path)
        assert os.path.exists(depth_path)

        if ".png" in name:
            # Read image
            rgb = cv2.cvtColor(cv2.imread(rgb_path, -1), cv2.COLOR_BGR2RGB) / 255.
            rgb = rgb[..., None].repeat(3, axis=2) if rgb.ndim == 2 else rgb  # HW1 or HWC
            if self.color_channel in [0, 1, 2]: rgb = rgb[..., self.color_channel, None]  # HW1 or HWC
            rgb = self.resize_crop(rgb, (self.H, self.W), data_format="hwc", position="L")

            # Read depth
            depth = cv2.imread(depth_path, -1) / 255
            # depth = depth**(2.2)
            depth = depth[..., None] if depth.ndim == 2 else depth  # HW1 or HWC
            depth = depth[..., 0, None] if depth.shape[-1] == 3 else depth  # 1 -> C
            depth = self.resize_crop(depth, (self.H, self.W), data_format="hwc", position="L")

            # depth2diopter
            depth = cv2.normalize(depth, None, 1 / 48, 0.95, cv2.NORM_MINMAX)
            depth = depth[..., None] if depth.ndim == 2 else depth  # HW1 or HWC
            depth = np.clip(depth, 1 / (self.depthScale * self.diopterScale), 1)
            diopter = 1 / (self.depthScale * depth) / self.diopterScale
            diopter = 1 - depth

            # Concat and toTensor
            img_diopter = torch.concat([torch.from_numpy(rgb.copy()), torch.from_numpy(diopter)], dim=2).permute(2, 0,
                                                                                                                 1)  # 2HW or 4HW
            # img_diopter = self.resize_crop(img_diopter, (self.H, self.W), data_format="CHW", position="C")

            # if self.transform:
            #     if torch.rand(1) > 0.5:
            #         img_diopter = torchvision.transforms.v2.functional.horizontal_flip(img_diopter)
            #
            #     if torch.rand(1) > 0.5:
            #         img_diopter = torchvision.transforms.v2.functional.vertical_flip(img_diopter)

            # Convert to CHW format
            return img_diopter.to(torch.float32), name  # (C+1)HW
        elif ".exr" in name:
            # Process rgb image
            im = cv2.imread(rgb_path, -1)[..., :3]
            im, im_max, im_min = normalize_rgb_exr(im)  # bgr to rgb & norm

            if self.color_channel in [0, 1, 2]:  # single color vs. full color
                im = im[:, :, self.color_channel, None]  # HW1
            else:
                im = im[:, :, self.color_channel]  # HW3

            cleanRGB = torch.from_numpy(im).permute(2, 0, 1)  # CHW, numpy to tensor
            cleanRGB = self.resize_f(cleanRGB)

            # Process depth
            # depth = cv2.imread(depth_path, -1)[..., 0]  # HW
            # depth = np.clip(depth, 0, self.depthScale)
            # depth = depth/self.depthScale
            # # depth = cv2.normalize(depth, None, 0, 1, cv2.NORM_MINMAX)
            # # depth = np.clip(depth, 1/(self.depthScale*self.diopterScale), 1)
            # # depth = rescale_depth_exr(depth, self.depthScale)
            #
            # depth = torch.from_numpy(depth)[None, ...]  # 1HW, numpy to tensor
            # depth = self.resize_f(depth)
            # diopter = 1 / (self.depthScale * depth) / self.diopterScale

            depth = cv2.imread(depth_path, -1)[..., 0]  # HW
            depth = np.clip(depth, 0, self.depthScale)
            depth = rescale_depth_exr(depth, self.depthScale)

            depth = torch.from_numpy(depth)[None, ...]  # 1HW, numpy to tensor
            depth = self.resize_f(depth)
            diopter = 1 / (self.depthScale * depth) / self.diopterScale
            # diopter = 1 - depth

            img_diopter = torch.concatenate([cleanRGB, diopter], dim=0)  # (C+1)HW
            return img_diopter, name

    def __showexample__(self, idx):
        img_diopter = self.__getitem__(idx)
        img_diopter = img_diopter.numpy()
        img, diopter = img_diopter[0, ...], img_diopter[1, ...]
        plt.imshow(img, cmap='gray')
        plt.show()

        plt.imshow(diopter, cmap='gray')
        plt.show()

class dataset_png_trans(Dataset):
    def __init__(self, front_rgb_dir, front_depth_dir, rear_rgb_dir, rear_depth_dir, H, W, depthScale, diopterScale, transform=None, color_channel="rgb"):
        self.front_rgb_dir = front_rgb_dir
        self.front_depth_dir = front_depth_dir
        self.rear_rgb_dir = rear_rgb_dir
        self.rear_depth_dir = rear_depth_dir
        self.H, self.W = H, W
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.resize_crop = resize_crop
        self.resize_f = v2.Resize((self.H, self.W), interpolation=v2.InterpolationMode.BILINEAR)
        self.transform = transform
        color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
        self.color_channel = color_index_dic[color_channel.lower()]
        self.name_list = os.listdir(self.front_rgb_dir)
        self.num_samples = len(os.listdir(self.front_rgb_dir))

        assert os.listdir(self.front_rgb_dir) == os.listdir(self.front_depth_dir)
        assert os.path.exists(self.front_rgb_dir)
        assert os.path.exists(self.front_depth_dir)
        assert len(os.listdir(self.front_rgb_dir)) == len(os.listdir(self.front_depth_dir))
        assert os.listdir(self.rear_rgb_dir) == os.listdir(self.rear_depth_dir)
        assert os.path.exists(self.rear_rgb_dir)
        assert os.path.exists(self.rear_depth_dir)
        assert len(os.listdir(self.rear_rgb_dir)) == len(os.listdir(self.rear_depth_dir))
        assert os.listdir(self.front_rgb_dir) == os.listdir(self.rear_rgb_dir)
        assert len(os.listdir(self.front_rgb_dir)) == len(os.listdir(self.rear_rgb_dir))
        assert self.num_samples > 0

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        name = self.name_list[idx]

        front_rgb_path = os.path.join(self.front_rgb_dir, name)
        front_depth_path = os.path.join(self.front_depth_dir, name)
        rear_rgb_path = os.path.join(self.rear_rgb_dir, name)
        rear_depth_path = os.path.join(self.rear_depth_dir, name)
        assert os.path.exists(front_rgb_path)
        assert os.path.exists(front_depth_path)
        assert os.path.exists(rear_rgb_path)
        assert os.path.exists(rear_depth_path)

        if ".png" in name:
            # Read image
            front_rgb = cv2.cvtColor(cv2.imread(front_rgb_path, -1), cv2.COLOR_BGR2RGB) / 255.
            front_rgb = front_rgb[..., None].repeat(3, axis=2) if front_rgb.ndim == 2 else front_rgb  # HW1 or HWC
            if self.color_channel in [0, 1, 2]: front_rgb = front_rgb[..., self.color_channel, None]  # HW1 or HWC
            front_rgb = self.resize_crop(front_rgb, (self.H, self.W), data_format="hwc", position="L")

            rear_rgb = cv2.cvtColor(cv2.imread(rear_rgb_path, -1), cv2.COLOR_BGR2RGB) / 255.
            rear_rgb = rear_rgb[..., None].repeat(3, axis=2) if rear_rgb.ndim == 2 else rear_rgb  # HW1 or HWC
            if self.color_channel in [0, 1, 2]: rear_rgb = rear_rgb[..., self.color_channel, None]  # HW1 or HWC
            rear_rgb = self.resize_crop(rear_rgb, (self.H, self.W), data_format="hwc", position="L")

            # Read depth
            front_depth = cv2.imread(front_depth_path, -1) / 255.
            # front_depth = front_depth**(2.2)
            front_depth = front_depth[..., None] if front_depth.ndim == 2 else front_depth  # HW1 or HWC
            front_depth = front_depth[..., 0, None] if front_depth.shape[-1] == 3 else front_depth  # 1 -> C
            front_depth = self.resize_crop(front_depth, (self.H, self.W), data_format="hwc", position="L")

            rear_depth = cv2.imread(rear_depth_path, -1) / 255.
            # rear_depth = rear_depth**(2.2)
            rear_depth = rear_depth[..., None] if rear_depth.ndim == 2 else rear_depth  # HW1 or HWC
            rear_depth = rear_depth[..., 0, None] if rear_depth.shape[-1] == 3 else rear_depth  # 1 -> C
            rear_depth = self.resize_crop(rear_depth, (self.H, self.W), data_format="hwc", position="L")

            # depth2diopter
            front_depth = cv2.normalize(front_depth, None, 1 / 48, 0.95, cv2.NORM_MINMAX)
            front_depth = front_depth[..., None] if front_depth.ndim == 2 else front_depth  # HW1 or HWC
            front_depth = np.clip(front_depth, 1 / (self.depthScale * self.diopterScale), 1)
            front_diopter = 1 / (self.depthScale * front_depth) / self.diopterScale
            front_diopter = 1 - front_depth

            rear_depth = cv2.normalize(rear_depth, None, 1 / 48, 0.95, cv2.NORM_MINMAX)
            rear_depth = rear_depth[..., None] if rear_depth.ndim == 2 else rear_depth  # HW1 or HWC
            rear_depth = np.clip(rear_depth, 1 / (self.depthScale * self.diopterScale), 1)  
            rear_diopter = 1 / (self.depthScale * rear_depth) / self.diopterScale
            rear_diopter = 1 - rear_depth

            # Concat and toTensor
            front_img_diopter = torch.concat([torch.from_numpy(front_rgb.copy()),
                                              torch.from_numpy(front_diopter)], dim=2).permute(2, 0, 1)  # 2HW or 4HW
            rear_img_diopter = torch.concat([torch.from_numpy(rear_rgb.copy()),
                                             torch.from_numpy(rear_diopter)], dim=2).permute(2, 0,1)  # 2HW or 4HW
            # img_diopter = self.resize_crop(img_diopter, (self.H, self.W), data_format="CHW", position="C")

            # if self.transform:
            #     if torch.rand(1) > 0.5:
            #         img_diopter = torchvision.transforms.v2.functional.horizontal_flip(img_diopter)
            #
            #     if torch.rand(1) > 0.5:
            #         img_diopter = torchvision.transforms.v2.functional.vertical_flip(img_diopter)

            # Convert to CHW format
            return front_img_diopter.to(torch.float32), rear_img_diopter.to(torch.float32), torch.tensor(120/255., dtype=torch.float32), name  # (C+1)HW
        elif ".exr" in name:
            # Process rgb image
            front_im = cv2.imread(front_rgb_path, -1)[..., :3]
            front_im, front_im_max, front_im_min = normalize_rgb_exr(front_im)  # bgr to rgb & norm
            if self.color_channel in [0, 1, 2]:  # single color vs. full color
                front_im = front_im[:, :, self.color_channel, None]  # HW1
            else:
                front_im = front_im[:, :, self.color_channel]  # HW3
            front_cleanRGB = torch.from_numpy(front_im).permute(2, 0, 1)  # CHW, numpy to tensor
            front_cleanRGB = self.resize_f(front_cleanRGB)

            rear_im = cv2.imread(rear_rgb_path, -1)[..., :3]
            rear_im, rear_im_max, rear_im_min = normalize_rgb_exr(rear_im)  # bgr to rgb & norm
            if self.color_channel in [0, 1, 2]:  # single color vs. full color
                rear_im = rear_im[:, :, self.color_channel, None]  # HW1
            else:
                rear_im = rear_im[:, :, self.color_channel]  # HW3
            rear_cleanRGB = torch.from_numpy(rear_im).permute(2, 0, 1)  # CHW, numpy to tensor
            rear_cleanRGB = self.resize_f(rear_cleanRGB)    


            # Process depth
            # depth = cv2.imread(depth_path, -1)[..., 0]  # HW
            # depth = np.clip(depth, 0, self.depthScale)
            # depth = depth/self.depthScale
            # # depth = cv2.normalize(depth, None, 0, 1, cv2.NORM_MINMAX)
            # # depth = np.clip(depth, 1/(self.depthScale*self.diopterScale), 1)
            # # depth = rescale_depth_exr(depth, self.depthScale)
            #
            # depth = torch.from_numpy(depth)[None, ...]  # 1HW, numpy to tensor
            # depth = self.resize_f(depth)
            # diopter = 1 / (self.depthScale * depth) / self.diopterScale

            front_depth = cv2.imread(front_depth_path, -1)[..., 0]  # HW
            front_depth = np.clip(front_depth, 0, self.depthScale)
            front_depth = rescale_depth_exr(front_depth, self.depthScale)
            front_depth = torch.from_numpy(front_depth)[None, ...]  # 1HW, numpy to tensor
            front_depth = self.resize_f(front_depth)
            front_diopter = 1 / (self.depthScale * front_depth) / self.diopterScale
            # front_diopter = 1 - front_depth

            rear_depth = cv2.imread(rear_depth_path, -1)[..., 0]  # HW
            rear_depth = np.clip(rear_depth, 0, self.depthScale)
            rear_depth = rescale_depth_exr(rear_depth, self.depthScale)
            rear_depth = torch.from_numpy(rear_depth)[None, ...]  # 1HW, numpy to tensor
            rear_depth = self.resize_f(rear_depth)
            rear_diopter = 1 / (self.depthScale * rear_depth) / self.diopterScale
            # rear_diopter = 1 - rear_depth

            front_img_diopter = torch.concatenate([front_cleanRGB, front_diopter], dim=0)  # (C+1)HW
            rear_img_diopter = torch.concatenate([rear_cleanRGB, rear_diopter], dim=0)  # (C+1)HW
            return front_img_diopter, rear_img_diopter, name
        return None

    def __showexample__(self, idx):
        front_img_diopter, rear_img_diopter, name = self.__getitem__(idx)
        front_img_diopter = front_img_diopter.numpy()
        front_img, front_diopter = front_img_diopter[0, ...], front_img_diopter[1, ...]
        plt.imshow(front_img, cmap='gray')
        plt.show()

        plt.imshow(front_diopter, cmap='gray')
        plt.show()

        rear_img_diopter = rear_img_diopter.numpy()
        rear_img, rear_diopter = rear_img_diopter[0, ...], rear_img_diopter[1, ...]
        plt.imshow(rear_img, cmap='gray')
        plt.show()

        plt.imshow(rear_diopter, cmap='gray')   
        plt.show()

class dataset_th(Dataset):
    def __init__(self, img_dir, depth_dir, H, W, depthScale, diopterScale,
                 transform=None, color_channel="rgb"):
        self.img_dir = img_dir
        self.depth_dir = depth_dir
        self.H = H
        self.W = W
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.resize_f = v2.Resize((self.H, self.W), interpolation=v2.InterpolationMode.BILINEAR)
        self.transform = transform

        color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
        self.color_channel = color_index_dic[color_channel.lower()]

        self.validSceneIdxList = os.listdir(img_dir)
        self.numScenes = len(self.validSceneIdxList)

        if self.numScenes == 0:
            raise ValueError("Error: please correct data path!")

        self.numSamples = self.numScenes

    def __len__(self):
        return self.numSamples

    def __getitem__(self, idx):
        scene_name = self.validSceneIdxList[idx]

        rgb_path = self.img_dir + "/" + scene_name
        depth_path = self.depth_dir + "/" + scene_name
        assert os.path.exists(rgb_path)
        assert os.path.exists(depth_path)

        # Process rgb image
        im = cv2.cvtColor(cv2.imread(rgb_path, -1), cv2.COLOR_BGR2RGB)

        if self.color_channel in [0, 1, 2]:  # single color vs. full color
            im = im[:, :, self.color_channel, None]  # HW1
        else:
            im = im[:, :, self.color_channel]  # HW3

        cleanRGB = torch.from_numpy(im).permute(2, 0, 1)  # CHW, numpy to tensor
        cleanRGB = self.resize_f(cleanRGB)

        # # Process depth
        # im = cv2.imread(depth_path, -1)[..., 0]  # HW
        # im = np.clip(im*self.depthScale, 0, self.depthScale)
        # im = rescale_depth_exr(im, self.depthScale)
        #
        # depth = torch.from_numpy(im)[None, ...]  # 1HW, numpy to tensor
        # depth = self.resize_f(depth)
        # diopter = 1 / (self.depthScale * depth) / self.diopterScale

        im = cv2.imread(depth_path, -1)[..., 0]  # HW
        depth = torch.from_numpy(im)[None, ...]  # 1HW, numpy to tensor
        depth = self.resize_f(depth)
        diopter = torch.max(depth) - depth

        img_depth = torch.concatenate([cleanRGB, diopter], dim=0)  # (C+1)HW

        return img_depth, scene_name  # (C+1)HW

    def __showexample__(self, idx):
        img_depth = self.__getitem__(idx).numpy()
        img, depth = img_depth[0, ...], img_depth[1, ...]
        plt.imshow(img, cmap='gray')
        plt.show()

        plt.imshow(depth, cmap='gray')
        plt.show()


class dataset_th_preload(Dataset):
    def __init__(self, img_dir, depth_dir, H, W, depthScale, diopterScale,
                 transform=None, color_channel="rgb", return_name=True):
        self.img_dir = img_dir
        self.depth_dir = depth_dir
        self.H = H
        self.W = W
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.resize_f = v2.Resize((self.H, self.W), interpolation=v2.InterpolationMode.BILINEAR)
        self.transform = transform
        self.return_name = return_name

        if "red" in color_channel or "blue" in color_channel or "green" in color_channel:
            color_index_dic = {"red": 0, "green": 1, "blue": 2, "rgb": (0, 1, 2)}
        else:
            color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
        self.color_channel = color_index_dic[color_channel.lower()]

        self.validSceneIdxList = os.listdir(img_dir)
        self.numScenes = len(self.validSceneIdxList)

        if self.numScenes == 0:
            raise ValueError("Error: please correct data path!")

        self.numSamples = self.numScenes

        self.img_depth_list = []
        for scene_name in self.validSceneIdxList:
            print(f"Loading scene {scene_name}")
            rgb_path = self.img_dir + "/" + scene_name
            depth_path = self.depth_dir + "/" + scene_name
            assert os.path.exists(rgb_path)
            assert os.path.exists(depth_path)

            # Process rgb image
            im = cv2.cvtColor(cv2.imread(rgb_path, -1), cv2.COLOR_BGR2RGB)
            if self.color_channel in [0, 1, 2]:  # single color vs. full color
                im = im[:, :, self.color_channel, None]  # HW1
            else:
                im = im[:, :, self.color_channel]  # HW3
            cleanRGB = torch.from_numpy(im).permute(2, 0, 1)  # CHW, numpy to tensor
            cleanRGB = self.resize_f(cleanRGB)

            # # Process depth
            # im = cv2.imread(depth_path, -1)[..., 0]  # HW
            # im = np.clip(im*self.depthScale, 0, self.depthScale)
            # im = rescale_depth_exr(im, self.depthScale)
            # depth = torch.from_numpy(im)[None, ...]  # 1HW, numpy to tensor
            # depth = self.resize_f(depth)
            # diopter = 1 / (self.depthScale * depth) / self.diopterScale

            im = cv2.imread(depth_path, -1)[..., 0]  # HW
            depth = torch.from_numpy(im)[None, ...]  # 1HW, numpy to tensor
            depth = self.resize_f(depth)
            diopter = torch.max(depth) - depth

            self.img_depth_list.append(torch.concatenate([cleanRGB, diopter], dim=0))    # (C+1)HW

    def __len__(self):
        return self.numSamples

    def __getitem__(self, idx):
        scene_name = self.validSceneIdxList[idx]
        img_depth = self.img_depth_list[idx]

        if self.return_name:
            return img_depth, scene_name  # (C+1)HW
        else:
            return img_depth

    def __showexample__(self, idx):
        img_depth = self.__getitem__(idx).numpy()
        img, depth = img_depth[0, ...], img_depth[1, ...]
        plt.imshow(img, cmap='gray')
        plt.show()

        plt.imshow(depth, cmap='gray')
        plt.show()


class dataset_exr_w_holo(Dataset):
    def __init__(self, data_path, fs_index, data_holo_path, num_frame, H, W, H_org, W_org,
                 startSceneIDX, endSceneIDX, depthScale, diopterScale, load_fs=True,
                 transform=None, color_channel="rgb"):
        self.data_path = data_path
        self.data_holo_path = data_holo_path
        self.fs_index = fs_index
        self.num_frame = num_frame
        self.N = len(fs_index)
        self.H = H
        self.W = W
        self.H_org = H_org
        self.W_org = W_org
        self.load_fs = load_fs
        self.startSceneIDX = startSceneIDX
        self.endSceneIDX = endSceneIDX
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.resize_f = v2.Resize((self.H, self.W), interpolation=v2.InterpolationMode.BILINEAR)
        # self.resize_f = v2.Resize((1920, 1920), interpolation=v2.InterpolationMode.BILINEAR)
        self.transform = transform

        color_index_dic = {"r": 0, "g": 1, "b": 2, "rgb": (0, 1, 2)}
        self.color_channel = color_index_dic[color_channel.lower()]

        self.validSceneIdxList = [s for s in range(startSceneIDX, endSceneIDX + 1) if
                                  os.path.exists(f"{data_path}/seed{s:04d}/")]
        self.numScenes = len(self.validSceneIdxList)

        if self.numScenes == 0:
            raise ValueError("Error: please correct data path!")

        self.numSamples = self.numScenes

    def __len__(self):
        return self.numSamples

    def __getitem__(self, idx):
        scene_num = self.validSceneIdxList[idx]

        rgb_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/clean_pass_rgb.exr"
        holo_path_list = [f"{self.data_holo_path}/seed{scene_num:04d}/{self.num_frame}/seed{scene_num:04d}_{i}.png" for i in range(self.num_frame)]
        depth_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/clean_pass_depth_rgb.exr"
        assert os.path.exists(rgb_path)
        assert os.path.exists(depth_path)

        # Process rgb image
        im = cv2.imread(rgb_path, -1)[..., :3]
        im, im_max, im_min = normalize_rgb_exr(im)  # bgr to rgb & norm

        if self.color_channel in [0, 1, 2]:  # single color vs. full color
            im = im[:, :, self.color_channel, None]  # HW1
        else:
            im = im[:, :, self.color_channel]  # HW3

        cleanRGB = torch.from_numpy(im).permute(2, 0, 1)  # CHW, numpy to tensor
        # position = "C"
        # cleanRGB = resize_crop(cleanRGB, self.resize_f, position=position, data_format="CHW")
        cleanRGB = self.resize_f(cleanRGB)

        # # Process holograms
        # holo_list = []
        # for holo_path in holo_path_list:
        #     holo_f = cv2.imread(holo_path, -1)
        #     if len(holo_f.shape) == 2:
        #         holo_f = holo_f[..., None]  # HW1
        #     elif len(holo_f.shape) == 3:
        #         holo_f = cv2.cvtColor(holo_f, cv2.COLOR_BGR2RGB)   # HW3
        #         if self.color_channel in [0, 1, 2]:  # single color vs. full color
        #             holo_f = holo_f[:, :, self.color_channel, None]  # HW1
        #         else:
        #             holo_f = holo_f[:, :, self.color_channel]  # HW3
        #
        #     holo_f = torch.from_numpy(holo_f/255*2*np.pi).permute(2, 0, 1)  # CHW, numpy to tensor
        #     holo_list.append(holo_f)
        #     # assert self.H == self.W and self.H == 1024
        # holo = torch.concat(holo_list, dim=0)   # C*numframe HW

        # Process depth
        im = cv2.imread(depth_path, -1)[..., 0]  # HW
        im = np.clip(im, 0, self.depthScale)
        im = rescale_depth_exr(im, self.depthScale)

        depth = torch.from_numpy(im)[None, ...]  # 1HW, numpy to tensor
        # depth = resize_crop(depth, self.resize_f, position=position, data_format="CHW")
        depth = self.resize_f(depth)
        diopter = 1 / (self.depthScale * depth) / self.diopterScale

        img_depth = torch.concatenate([cleanRGB, diopter], dim=0)  # (C+1)HW

        if self.load_fs:
            focal_stack = []
            for i in self.fs_index:
                frame_path = f"{self.data_path}/seed{scene_num:04d}/{self.W_org}/frame{i:04d}.exr"

                if os.path.exists(frame_path):
                    im = cv2.imread(frame_path, -1)[..., :3]
                    im = rescale_rgb_exr(im, im_max, im_min)  # bgr to rgb & norm

                    if self.color_channel in [0, 1, 2]:
                        # single color vs. full color
                        patch = im[:, :, self.color_channel, None]
                    else:
                        patch = im[:, :, self.color_channel]

                    focal_stack.append(torch.from_numpy(patch).permute(2, 0, 1))  # CHW, numpy to tensor
            focal_stack = torch.stack(focal_stack, dim=0)   # 40 CHW
            # focal_stack = resize_crop(focal_stack, self.resize_f, position=position, data_format="CHW")
            focal_stack = self.resize_f(focal_stack)

            if self.transform:
                if torch.rand(1) > 0.5:
                    img_depth = torchvision.transforms.v2.functional.horizontal_flip(img_depth)
                    focal_stack = torchvision.transforms.v2.functional.horizontal_flip(focal_stack)

                if torch.rand(1) > 0.5:
                    img_depth = torchvision.transforms.v2.functional.vertical_flip(img_depth)
                    focal_stack = torchvision.transforms.v2.functional.vertical_flip(focal_stack)

            # Convert to CHW format
            # return img_depth, focal_stack, holo  # (C+1)HW, DCHW, C*num_frame HW
            return img_depth, focal_stack  # (C+1)HW, DCHW, C*num_frame HW
        else:
            # return img_depth, holo  # (C+1)HW
            return img_depth  # (C+1)HW

    def __showexample__(self, idx):
        img_depth, focal_stack = self.__getitem__(idx)
        img_depth, focal_stack = img_depth.numpy(), focal_stack.numpy()
        img, depth = img_depth[0, ...], img_depth[1, ...]
        plt.imshow(img, cmap='gray')
        plt.show()

        plt.imshow(depth, cmap='gray')
        plt.show()

        plt.imshow(focal_stack[10, ...], cmap='gray')
        plt.show()


if __name__ == "__main__":
    dataset = dataset_th("../THv1/train_384/img",
                         "../../../THv1/train_384/depth",
                         1024, 1024, 12, 4,
                         color_channel="g")
    print(dataset.__len__())

    cv2.imwrite("tmp.png", dataset.__getitem__(0)[1, ...].numpy()*255)
    cv2.imwrite("tmp2.png", dataset.__getitem__(0)[0, ...].numpy()*255)
# preprocess.py
import numpy as np
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"

import cv2
import torch
from matplotlib import pyplot as plt

def normalize_rgb_exr(im):
    im = np.power(abs(np.asarray(im)), 1/2.2)  # b-g-r
    im = np.flip(im, axis=2)  # r-g-b
    im_max = np.amax(im)
    im_min = 0
    im = (im - im_min) / (im_max - im_min)  # normalize
    return im, im_max, im_min

def normalize_rgb(im):
    im = abs(np.asarray(im))  # r-g-b
    im_max = np.amax(im)
    im_min = 0
    im = (im - im_min) / (im_max - im_min)  # normalize
    return im, im_max, im_min


def rescale_rgb_exr(im, im_max, im_min):
    im = np.power(abs(np.asarray(im)), 1/2.2)  # b-g-r
    im = np.flip(im, axis=2)  # r-g-b
    im = (im - im_min) / (im_max - im_min)
    return im

def rescale_depth_exr(im, depthScale):
    im = im / depthScale
    return im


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
                    patch = im[row * patch_shift:row * patch_shift + H, col * patch_shift:col * patch_shift + W, :numChannels]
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
                        patch = im[row * patch_shift:row * patch_shift + H, col * patch_shift:col * patch_shift + W, :numChannels]
                        idx_patch = row * num_patch_per_col + col
                        for c in range(numChannels):
                            idx = s * num_patch_per_img * numChannels + idx_patch * numChannels + c
                            focal_stack[idx, :, :, i] = torch.from_numpy(patch[:, :, c])

    print("data imported")
    return focal_stack, dp_focal, numScenes, numTrainSamples, numEvalSamples, cleanRGB, depth, diopter, validSceneIdxList

class dataset_exr(Dataset):
    def __init__(self, data_path, N, H, W, imH, imW, dp_focal, fov, D, startSceneIDX, endSceneIDX,
                 numChannels, depthScale, diopterScale, LOAD_FS, LOAD_RGBD):
        self.data_path = data_path
        self.N = N
        self.H = H
        self.W = W
        self.imH = imH
        self.imW = imW
        self.dp_focal = dp_focal
        self.fov = fov
        self.D = D
        self.startSceneIDX = startSceneIDX
        self.endSceneIDX = endSceneIDX
        self.numChannels = numChannels
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.LOAD_FS = LOAD_FS
        self.LOAD_RGBD = LOAD_RGBD

        self.validSceneIdxList = [s for s in range(startSceneIDX, endSceneIDX + 1) if
                                  os.path.exists(f"{data_path}/seed{s:04d}/")]
        self.numScenes = len(self.validSceneIdxList)

        if self.numScenes == 0:
            raise ValueError("Error: please correct data path!")

        self.patch_shift = np.int32(np.floor(W / 2))
        num_patch_per_row = np.floor((imW - W) / self.patch_shift + 1).astype(int)
        num_patch_per_col = np.floor((imH - H) / self.patch_shift + 1).astype(int)
        self.num_patch_per_img = num_patch_per_row * num_patch_per_col
        self.numSamples = self.numScenes * self.num_patch_per_img * numChannels

    def __len__(self):
        return self.numSamples

    def __getitem__(self, idx):
        scene_idx = idx // (self.num_patch_per_img * self.numChannels)
        patch_idx = (idx % (self.num_patch_per_img * self.numChannels)) // self.numChannels
        channel_idx = idx % self.numChannels

        scene_num = self.validSceneIdxList[scene_idx]

        num_patch_per_row = np.floor((self.imW - self.W) / self.patch_shift + 1).astype(int)
        row = patch_idx // num_patch_per_row
        col = patch_idx % num_patch_per_row

        patch_start_row = row * self.patch_shift
        patch_start_col = col * self.patch_shift

        focal_stack = torch.zeros((self.N, self.H, self.W), dtype=torch.float32)
        cleanRGB = torch.zeros((self.H, self.W), dtype=torch.float32)
        depth = torch.zeros((self.H, self.W), dtype=torch.float32)
        diopter = torch.zeros((self.H, self.W), dtype=torch.float32)

        if self.LOAD_RGBD:
            clean_pass_rgb_path = f"{self.data_path}/seed{scene_num:04d}/{self.imW}/clean_pass_rgb.exr"
            clean_pass_depth_rgb_path = f"{self.data_path}/seed{scene_num:04d}/{self.imW}/clean_pass_depth_rgb.exr"

            # clean_pass_rgb_path = f"{self.data_path}/seed{scene_num:04d}/{self.imW}/in_clean_pass.exr"
            # clean_pass_depth_rgb_path = f"{self.data_path}/seed{scene_num:04d}/{self.imW}/clean_pass_depth_rgb.exr"

            if os.path.exists(clean_pass_rgb_path):
                im = cv2.imread(clean_pass_rgb_path, -1)[..., :self.numChannels]
                im, im_max, im_min = normalize_rgb_exr(im)
                patch = im[patch_start_row:patch_start_row + self.H,
                        patch_start_col:patch_start_col + self.W, :]
                cleanRGB = torch.from_numpy(patch[:, :, channel_idx])

                im = cv2.imread(clean_pass_depth_rgb_path, -1)[..., 0]
                im = rescale_depth_exr(im, self.depthScale)
                patch = im[patch_start_row:patch_start_row + self.H,
                        patch_start_col:patch_start_col + self.W]
                depth = torch.from_numpy(patch)
                diopter = 1 / (self.depthScale * depth) / self.diopterScale

        if self.LOAD_FS:
            for i, focal in enumerate(self.dp_focal):
                frame_path = f"{self.data_path}/seed{scene_num:04d}/{self.imW}/frame{i:04d}.exr"
                # frame_path = f"{self.data_path}/seed{scene_num:04d}/{self.imW}/in_frame{i:04d}.exr"
                if os.path.exists(frame_path):
                    im = cv2.imread(frame_path, -1)[..., :self.numChannels]
                    im = rescale_rgb_exr(im, im_max, im_min)
                    patch = im[patch_start_row:patch_start_row + self.H,
                            patch_start_col:patch_start_col + self.W, :]
                    focal_stack[i] = torch.from_numpy(patch[:, :, channel_idx])

        # Convert to CHW format
        return torch.stack([cleanRGB, diopter], dim=0), focal_stack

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


class dataset_exr_preload(Dataset):
    def __init__(self, data_path, N, H, W, imH, imW, dp_focal, fov, D, startSceneIDX, endSceneIDX,
                 numChannels, depthScale, diopterScale, LOAD_FS, LOAD_RGBD):
        print("Initializing preload dataset...")
        
        self.data_path = data_path
        self.N = N
        self.H = H
        self.W = W
        self.imH = imH
        self.imW = imW
        self.dp_focal = dp_focal
        self.fov = fov
        self.D = D
        self.startSceneIDX = startSceneIDX
        self.endSceneIDX = endSceneIDX
        self.numChannels = numChannels
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.LOAD_FS = LOAD_FS
        self.LOAD_RGBD = LOAD_RGBD

        self.validSceneIdxList = [s for s in range(startSceneIDX, endSceneIDX + 1) if
                                  os.path.exists(f"{data_path}/seed{s:04d}/")]
        self.numScenes = len(self.validSceneIdxList)

        if self.numScenes == 0:
            raise ValueError("Error: please correct data path!")

        self.patch_shift = np.int32(np.floor(W / 2))
        self.num_patch_per_row = np.floor((imW - W) / self.patch_shift + 1).astype(int)
        self.num_patch_per_col = np.floor((imH - H) / self.patch_shift + 1).astype(int)
        self.num_patch_per_img = self.num_patch_per_row * self.num_patch_per_col
        self.numSamples = self.numScenes * self.num_patch_per_img * numChannels

        # Preload all data into memory
        print(f"Preloading {self.numSamples} samples from {self.numScenes} scenes...")
        self._preload_data()
        print("Data preloading completed!")

    def _preload_data(self):
        """Preload all data into CPU memory for fast access"""
        # Initialize storage tensors
        self.preloaded_focal_stacks = torch.zeros((self.numSamples, self.N, self.H, self.W), dtype=torch.float32)
        self.preloaded_clean_rgb = torch.zeros((self.numSamples, self.H, self.W), dtype=torch.float32)
        self.preloaded_diopter = torch.zeros((self.numSamples, self.H, self.W), dtype=torch.float32)
        
        sample_idx = 0
        
        for scene_idx, scene_num in enumerate(self.validSceneIdxList):
            print(f"Loading scene {scene_idx + 1}/{self.numScenes}: seed{scene_num:04d}")
            
            # Load RGB and depth data for this scene
            im_max, im_min = None, None
            scene_clean_rgb = None
            scene_depth = None
            scene_focal_stack = None
            
            if self.LOAD_RGBD:
                clean_pass_rgb_path = f"{self.data_path}/seed{scene_num:04d}/{self.imW}/clean_pass_rgb.exr"
                clean_pass_depth_rgb_path = f"{self.data_path}/seed{scene_num:04d}/{self.imW}/clean_pass_depth_rgb.exr"
                
                if os.path.exists(clean_pass_rgb_path):
                    # Load and normalize RGB
                    im = cv2.imread(clean_pass_rgb_path, -1)[..., :self.numChannels]
                    im, im_max, im_min = normalize_rgb_exr(im)
                    scene_clean_rgb = im
                    
                    # Load and rescale depth
                    im = cv2.imread(clean_pass_depth_rgb_path, -1)[..., 0]
                    scene_depth = rescale_depth_exr(im, self.depthScale)
            
            if self.LOAD_FS:
                # Load focal stack for this scene
                scene_focal_stack = np.zeros((self.N, self.imH, self.imW, self.numChannels), dtype=np.float32)
                for i, focal in enumerate(self.dp_focal):
                    frame_path = f"{self.data_path}/seed{scene_num:04d}/{self.imW}/frame{i:04d}.exr"
                    if os.path.exists(frame_path):
                        im = cv2.imread(frame_path, -1)[..., :self.numChannels]
                        if im_max is not None and im_min is not None:
                            im = rescale_rgb_exr(im, im_max, im_min)
                        else:
                            im, _, _ = normalize_rgb_exr(im)
                        scene_focal_stack[i] = im
            
            # Extract patches for all channels
            for patch_idx in range(self.num_patch_per_img):
                row = patch_idx // self.num_patch_per_row
                col = patch_idx % self.num_patch_per_row
                
                patch_start_row = row * self.patch_shift
                patch_start_col = col * self.patch_shift
                patch_end_row = patch_start_row + self.H
                patch_end_col = patch_start_col + self.W
                
                for channel_idx in range(self.numChannels):
                    # Extract patches and store in preloaded tensors
                    if self.LOAD_RGBD and scene_clean_rgb is not None:
                        rgb_patch = scene_clean_rgb[patch_start_row:patch_end_row, 
                                                   patch_start_col:patch_end_col, channel_idx]
                        self.preloaded_clean_rgb[sample_idx] = torch.from_numpy(rgb_patch)
                        
                        depth_patch = scene_depth[patch_start_row:patch_end_row, 
                                                 patch_start_col:patch_end_col]
                        depth_tensor = torch.from_numpy(depth_patch)
                        diopter_tensor = 1 / (self.depthScale * depth_tensor) / self.diopterScale
                        self.preloaded_diopter[sample_idx] = diopter_tensor
                    
                    if self.LOAD_FS and scene_focal_stack is not None:
                        for focal_idx in range(self.N):
                            fs_patch = scene_focal_stack[focal_idx, patch_start_row:patch_end_row,
                                                        patch_start_col:patch_end_col, channel_idx]
                            self.preloaded_focal_stacks[sample_idx, focal_idx] = torch.from_numpy(fs_patch)
                    
                    sample_idx += 1

    def __len__(self):
        return self.numSamples

    def __getitem__(self, idx):
        """Fast data access from preloaded memory"""
        if idx >= self.numSamples:
            raise IndexError(f"Index {idx} out of range for dataset of size {self.numSamples}")
        
        # Extract preloaded data
        clean_rgb = self.preloaded_clean_rgb[idx]
        diopter = self.preloaded_diopter[idx]
        focal_stack = self.preloaded_focal_stacks[idx]
        
        # Stack RGB and diopter for output format consistency
        img_depth = torch.stack([clean_rgb, diopter], dim=0)
        
        return img_depth, focal_stack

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
        
    def get_memory_usage(self):
        """Get approximate memory usage of preloaded data in MB"""
        total_elements = (self.preloaded_focal_stacks.numel() + 
                         self.preloaded_clean_rgb.numel() + 
                         self.preloaded_diopter.numel())
        # Each float32 element is 4 bytes
        memory_mb = (total_elements * 4) / (1024 * 1024)
        return memory_mb


class robot_exr_preload(Dataset):
    def __init__(self, data_path, N, imH, imW, dp_focal, numChannels, depthScale, diopterScale):
        print("Initializing preload dataset (original resolution)...")

        self.data_path = data_path
        self.N = N
        self.imH = imH
        self.imW = imW
        self.dp_focal = dp_focal
        self.numChannels = numChannels
        self.depthScale = depthScale
        self.diopterScale = diopterScale

        self.validSceneIdxList = ["robot"]
        self.numScenes = len(self.validSceneIdxList)

        if self.numScenes == 0:
            raise ValueError("Error: please correct data path!")

        # No patch extraction - work with full resolution images
        self.numSamples = self.numScenes

        # Preload all data into memory
        print(f"Preloading {self.numSamples} samples from {self.numScenes} scenes (full resolution, full color)...")
        self._preload_data()
        print("Data preloading completed!")

    def _preload_data(self):
        """Preload all data into CPU memory for fast access (full resolution, full color)"""
        # Initialize storage tensors for full resolution, full color images
        self.preloaded_focal_stacks = torch.zeros((self.numSamples, self.N, self.numChannels, self.imH, self.imW), dtype=torch.float32)
        self.preloaded_clean_rgb = torch.zeros((self.numSamples, self.numChannels, self.imH, self.imW), dtype=torch.float32)
        self.preloaded_diopter = torch.zeros((self.numSamples, self.imH, self.imW), dtype=torch.float32)

        sample_idx = 0

        for scene_idx, scene_num in enumerate(self.validSceneIdxList):
            print(f"Loading scene {scene_idx + 1}/{self.numScenes}: {scene_num}")

            clean_pass_rgb_path = f"{self.data_path}/{scene_num}/frame_0001_rgb.exr"
            clean_pass_depth_rgb_path = f"{self.data_path}/{scene_num}/frame_0001_depth.exr"

            # Load and normalize RGB
            im = cv2.imread(clean_pass_rgb_path, -1)[..., :self.numChannels]
            im, im_max, im_min = normalize_rgb_exr(im)
            scene_clean_rgb = im

            # Load and rescale depth
            im = cv2.imread(clean_pass_depth_rgb_path, -1)[..., 0]
            scene_depth = rescale_depth_exr(im, self.depthScale)

            # Load focal stack for this scene
            scene_focal_stack = np.zeros((self.N, self.imH, self.imW, self.numChannels), dtype=np.float32)
            for i, focal in enumerate(self.dp_focal):
                frame_path = f"{self.data_path}/{scene_num}/frame_0001_focal{i:02d}_accum.exr"
                im = cv2.imread(frame_path, -1)[..., :self.numChannels]
                if im_max is not None and im_min is not None:
                    im = rescale_rgb_exr(im, im_max, im_min)
                else:
                    im, _, _ = normalize_rgb_exr(im)
                scene_focal_stack[i] = im

            # Store full resolution, full color images
            # Store full resolution RGB (all channels)
            rgb_tensor = torch.from_numpy(scene_clean_rgb.transpose(2, 0, 1))  # Convert HWC to CHW
            self.preloaded_clean_rgb[sample_idx] = rgb_tensor

            # Store full resolution depth/diopter
            depth_tensor = torch.from_numpy(scene_depth)
            diopter_tensor = 1 / (self.depthScale * depth_tensor) / self.diopterScale
            self.preloaded_diopter[sample_idx] = diopter_tensor

            # Store full resolution focal stack (all channels)
            for focal_idx in range(self.N):
                fs_tensor = torch.from_numpy(scene_focal_stack[focal_idx].transpose(2, 0, 1))  # Convert HWC to CHW
                self.preloaded_focal_stacks[sample_idx, focal_idx] = fs_tensor

            sample_idx += 1

    def __len__(self):
        return self.numSamples

    def __getitem__(self, idx):
        """Fast data access from preloaded memory (full color)"""
        if idx >= self.numSamples:
            raise IndexError(f"Index {idx} out of range for dataset of size {self.numSamples}")

        # Extract preloaded data (full color)
        clean_rgb = self.preloaded_clean_rgb[idx]  # Shape: [C, H, W]
        diopter = self.preloaded_diopter[idx]      # Shape: [H, W]
        focal_stack = self.preloaded_focal_stacks[idx]  # Shape: [N, C, H, W]

        # Expand diopter to match RGB channels and stack
        diopter_expanded = diopter.unsqueeze(0).repeat(self.numChannels, 1, 1)  # Shape: [C, H, W]
        img_depth = torch.cat([clean_rgb, diopter_expanded], dim=0)  # Shape: [2*C, H, W]

        return img_depth, focal_stack


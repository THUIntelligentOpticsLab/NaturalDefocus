# module imports (top of file)
import torch
import torchvision
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import cv2
import os
import json
from torchvision.transforms import v2
import configparser
import sys
sys.path.append('../../../')
# from util import resize_crop

# from realistic_defocus.util import resize_crop

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"


def normalize_rgb_exr(im):
    im = torch.tensor(np.power(abs(np.asarray(im)), 1/2.2), dtype=torch.float32)
    im = torch.flip(im, dims=[2])
    im = torch.clamp(im, max=1.0)
    im_max = torch.max(im)
    im_min = 0.0
    im = (im - im_min) / (im_max - im_min)
    return im, im_max, im_min

def rescale_rgb_exr(im, im_max, im_min):
    im = torch.tensor(np.power(abs(np.asarray(im)), 1/2.2), dtype=torch.float32)
    im = torch.flip(im, dims=[2])
    im = torch.clamp(im, max=1.0)
    im = (im - im_min) / (im_max - im_min)
    return im

def rescale_depth_exr(im, depthScale):
    im = torch.tensor(im, dtype=torch.float32) / depthScale
    return im

def pad2targetsize(data, H=1024, W=1024):
    _, h, w = data.shape
    pad_h = H - h
    pad_w = W - w
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    data = torch.nn.functional.pad(data, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')

    return data

class DF_LightFieldDataset(Dataset):
    def __init__(self, data_path, H, W, imH, imW, numViewsYX, validSceneIdxList,
                 numChannels, depthScale, diopterScale, inputView_list,
                 device, full_color, supervisionView_list, return_seed=False, transform=True):
        print("Data loader (on-the-fly) initialized.")
        self.supervisionView_list = supervisionView_list
        self.device = device
        self.fullColor = full_color
        self.resize_f = v2.Resize((H, W), interpolation=v2.InterpolationMode.BILINEAR)
        self.return_seed = return_seed
        self.validSceneIdxList = validSceneIdxList
        self.divide_c = 1 if self.fullColor else 3
        self.transform = transform

        self.data_path = data_path
        self.H = H
        self.W = W
        self.imH = imH
        self.imW = imW
        self.numViewsYX = numViewsYX
        self.numChannels = numChannels
        self.depthScale = depthScale
        self.diopterScale = diopterScale
        self.inputView_list = inputView_list

        numScenes = len(validSceneIdxList)
        if numScenes == 0:
            raise ValueError("Error: please correct data path!")

        # Match preload behavior: read only the union of input and supervision views
        self.totalReadView_list = list(set(inputView_list + supervisionView_list))

        # Build samples list (scene-wise, and per-channel if grayscale-only)
        self.samples = []
        for v in validSceneIdxList:
            if self.fullColor:
                self.samples.append(v)
            else:
                for c in range(numChannels):
                    self.samples.append((v, c))
        print(f"{len(self.samples)} samples will be read on the fly.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.fullColor:
            scene_idx = self.samples[idx]
            color_channel = None
        else:
            scene_idx, color_channel = self.samples[idx]

        numViews = len(self.totalReadView_list)
        scene_rgb = torch.zeros((numViews, self.numChannels, self.H, self.W), dtype=torch.float32)
        scene_diopter = torch.zeros((numViews, self.H, self.W), dtype=torch.float32)

        # Populate `scene_rgb` and `scene_diopter` for views in totalReadView_list
        for viewY in range(self.numViewsYX[0]):
            for viewX in range(self.numViewsYX[1]):
                view = viewY * self.numViewsYX[1] + viewX
                if view not in self.totalReadView_list:
                    continue
                else:
                    v_idx = self.totalReadView_list.index(view)

                im_path = f"{self.data_path}/seed{scene_idx:04d}/{self.imW}/frame_rgb{view:04d}.exr"
                im = cv2.imread(im_path, -1)
                if im is not None:
                    im = im[..., :self.numChannels]
                    im, im_max, im_min = normalize_rgb_exr(im)
                    im = self.resize_f(im.permute(2, 0, 1))  # C, H, W
                    # im = pad2targetsize(im.permute(2, 0, 1), self.H, self.W) # CHW

                    scene_rgb[v_idx] = im[:, :self.H, :self.W]

                depth_path = f"{self.data_path}/seed{scene_idx:04d}/{self.imW}/frame_depth{view:04d}.exr"
                im_depth = cv2.imread(depth_path, -1)
                if im_depth is not None:
                    im_depth = im_depth[..., 0] # HW
                    im_depth = rescale_depth_exr(im_depth, self.depthScale)
                    im_depth = self.resize_f(torch.from_numpy(np.asarray(im_depth))[None])[0]    # HW
                    # im_depth = pad2targetsize(torch.from_numpy(np.asarray(im_depth))[None], self.H, self.W)[0] # HW
                    depth = im_depth[:self.H, :self.W]
                    scene_diopter[v_idx] = 1 / (self.depthScale * depth) / self.diopterScale

        # Channel selection matches preload behavior
        if self.fullColor:
            clean_rgb_for_sample = scene_rgb  # (numViews, 3, H, W)
        else:
            clean_rgb_for_sample = scene_rgb[:, color_channel, :, :]  # (numViews, H, W)

        diopter_for_sample = scene_diopter  # (numViews, H, W)

        # Build input tensors from inputView_list
        input_indices = [self.totalReadView_list.index(value) for value in self.inputView_list]
        input_lf = clean_rgb_for_sample[input_indices, ...]
        input_diopter = diopter_for_sample[input_indices, ...]

        if self.fullColor:
            train_x = torch.cat([input_lf, input_diopter.unsqueeze(1)], dim=1)  # (numInputViews, 4, H, W)
        else:
            train_x = torch.cat([input_lf.unsqueeze(1), input_diopter.unsqueeze(1)], dim=1)  # (numInputViews, 2, H, W)

        # Supervision views match preload behavior
        sup_indices = [self.totalReadView_list.index(value) for value in self.supervisionView_list]
        train_y = clean_rgb_for_sample[sup_indices, ...]

        if self.transform:
            if torch.rand(1) > 0.5:
                train_x = torchvision.transforms.v2.functional.horizontal_flip(train_x)
                train_y = torchvision.transforms.v2.functional.horizontal_flip(train_y)

            if torch.rand(1) > 0.5:
                train_x = torchvision.transforms.v2.functional.vertical_flip(train_x)
                train_y = torchvision.transforms.v2.functional.vertical_flip(train_y)

        if self.return_seed:
            return train_x, train_y, self.validSceneIdxList[idx // self.divide_c]
        else:
            return train_x, train_y

class DF_LightFieldDataset_preload(Dataset):
    def __init__(self, data_path, H, W, imH, imW, numViewsYX, validSceneIdxList,
                 numChannels, depthScale, diopterScale, inputView_list,
                 device, full_color, supervisionView_list, return_seed=False, transform=True):
        print(f"Loading data from {data_path}...")
        self.supervisionView_list = supervisionView_list
        self.device = device
        self.fullColor = full_color
        self.resize_f = v2.Resize((H, W), interpolation=v2.InterpolationMode.BILINEAR)
        self.return_seed = return_seed
        self.validSceneIdxList = validSceneIdxList
        self.divide_c = 1 if self.fullColor else 3
        self.transform = transform
        self.inputView_list = inputView_list

        numScenes = len(validSceneIdxList)
        if numScenes == 0:
            raise ValueError("Error: please correct data path!")
        self.totalReadView_list = list(set(inputView_list + supervisionView_list))
        # self.totalReadView_list.sort()  # small to large

        # numViews = numViewsYX[0] * numViewsYX[1]
        numViews = len(self.totalReadView_list)

        all_clean_rgb = []
        all_diopter = []

        for s, v in enumerate(validSceneIdxList):
            print(f"Loading scene {v:03d}")
            scene_rgb = torch.zeros((numViews, numChannels, H, W), dtype=torch.float32)
            scene_diopter = torch.zeros((numViews, H, W), dtype=torch.float32)

            for viewY in range(numViewsYX[0]):
                for viewX in range(numViewsYX[1]):
                    view = viewY * numViewsYX[1] + viewX
                    if not view in self.totalReadView_list:
                        continue
                    else:
                        idx = self.totalReadView_list.index(view)

                    im_path = f"{data_path}/seed{v:04d}/{imW}/frame_rgb{view:04d}.exr"
                    im = cv2.imread(im_path, -1)[..., :numChannels]
                    if im is None:
                        continue
                    im, im_max, im_min = normalize_rgb_exr(im)
                    im = self.resize_f(im.permute(2, 0, 1))  # C, H, W
                    # im = pad2targetsize(im.permute(2, 0, 1), H, W) # CHW

                    scene_rgb[idx] = im[:, :H, :W]

                    depth_path = f"{data_path}/seed{v:04d}/{imW}/frame_depth{view:04d}.exr"
                    im = cv2.imread(depth_path, -1)[..., 0]
                    if im is None:
                        continue
                    im = self.resize_f(rescale_depth_exr(im, depthScale)[None])[0]
                    # im = pad2targetsize(rescale_depth_exr(im, depthScale)[None], H, W)[0] # HW

                    depth = im[:H, :W]
                    scene_diopter[idx] = 1 / (depthScale * depth) / diopterScale

            # Split channels into separate samples
            if not full_color:
                for c in range(numChannels):
                    all_clean_rgb.append(scene_rgb[:, c, :, :]) # numViews, H, W
                    all_diopter.append(scene_diopter)   # numViews, H, W
            else:
                all_clean_rgb.append(scene_rgb) # numViews, 3, H, W
                all_diopter.append(scene_diopter) # numViews, H, W

        self.cleanRGB = torch.stack(all_clean_rgb)  # total_data, numViews, H, W / total_data, numViews, 3, H, W
        self.diopter = torch.stack(all_diopter) # total_data, numViews, H, W

        print(f"Data loaded from {data_path}.")

    def __len__(self):
        return self.cleanRGB.shape[0]

    def __getitem__(self, idx):
        input_lf = self.cleanRGB[idx, [self.totalReadView_list.index(value) for value in self.inputView_list], ...]    #  numInputViews, H, W / numInputViews, 3, H, W
        input_diopter = self.diopter[idx, [self.totalReadView_list.index(value) for value in self.inputView_list], ...]    #  numInputViews, H, W

        if self.fullColor:
            train_x = torch.cat([input_lf, input_diopter.unsqueeze(1)], dim=1)  # numInputViews, 4, H, W
        else:
            train_x = torch.cat([input_lf.unsqueeze(1), input_diopter.unsqueeze(1)], dim=1)  # numInputViews, 2, H, W
        train_y = self.cleanRGB[idx, [self.totalReadView_list.index(value) for value in self.supervisionView_list], ...]    #  numOutputViews, H, W /  numOutputViews, 3, H, W

        if self.transform:
            if torch.rand(1) > 0.5:
                train_x = torchvision.transforms.v2.functional.horizontal_flip(train_x)
                train_y = torchvision.transforms.v2.functional.horizontal_flip(train_y)

            if torch.rand(1) > 0.5:
                train_x = torchvision.transforms.v2.functional.vertical_flip(train_x)
                train_y = torchvision.transforms.v2.functional.vertical_flip(train_y)

        if self.return_seed:
            return train_x, train_y, self.validSceneIdxList[idx//self.divide_c]
        else:
            return train_x, train_y

class OLASLightFieldDataset_preload(Dataset):
    def __init__(self, data_dir, inputView_list, supervisionView_list, H, W, fullColor=True, ROIViewsYX=(9, 9), return_scene=True, transform=True):
        print(f"Loading data from {data_dir}...")

        self.data_dir = data_dir
        self.ROIViewsYX = ROIViewsYX
        self.scenes_list = [scene for scene in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, scene))]
        self.num_scene = len(self.scenes_list)
        self.inputView_list = inputView_list
        self.supervisionView_list = supervisionView_list
        self.return_scene = return_scene
        self.fullColor = fullColor
        self.transform = transform

        self.totalReadView_list = list(set(inputView_list + supervisionView_list))

        self.rgbd = dict()
        for scene in self.scenes_list:
            print(f"Loading scene {scene}")
            rgbd_scene = torch.zeros(len(self.totalReadView_list), 4, H, W, dtype=torch.float32)
            scene_dir = os.path.join(data_dir, scene)
            
            # read the camera.json file to extract the CameraRows and CameraColumns
            # cameras.json read CameraRows, CameraColumns
            if os.path.exists(os.path.join(scene_dir, "cameras.json")):
                camera_config = json.load(open(os.path.join(scene_dir, "cameras.json")))
                numViewsYX = (camera_config["CameraRows"], camera_config["CameraColumns"])
            # or parameters.cfg read num_cams_x, num_cams_y
            elif os.path.exists(os.path.join(scene_dir, "parameters.cfg")):
                cfg_path = os.path.join(scene_dir, "parameters.cfg")
                cfg = configparser.ConfigParser()
                # parameters.cfg uses INI style sections/keys
                cfg.read(cfg_path)
                try:
                    num_cams_x = cfg.getint("extrinsics", "num_cams_x")
                    num_cams_y = cfg.getint("extrinsics", "num_cams_y")
                except Exception as e:
                    raise ValueError(f"Failed to parse num_cams_x/y from {cfg_path}: {e}")
                # Map to (rows, cols) as (Y, X)
                numViewsYX = (num_cams_y, num_cams_x)
            else:
                raise FileNotFoundError(f"No cameras.json or parameters.cfg found in {scene_dir}")
            
            assert self.ROIViewsYX[0] <= numViewsYX[0] and self.ROIViewsYX[1] <= numViewsYX[1], \
                f"ROIViewsYX {self.ROIViewsYX} must be smaller than numViewsYX {numViewsYX}"

            # extract the central requireViewsYX index
            startY = (numViewsYX[0] - self.ROIViewsYX[0]) // 2
            startX = (numViewsYX[1] - self.ROIViewsYX[1]) // 2
            indices = [(startY + i, startX + j) for i in range(self.ROIViewsYX[0]) for j in range(self.ROIViewsYX[1])]

            # read the rgb and depth files
            for viewY, viewX in indices:
                view = (viewY - startY) * self.ROIViewsYX[1] + (viewX - startX)
                if view not in self.totalReadView_list:
                    continue
                else:
                    v_idx = self.totalReadView_list.index(view)

                rgb_path = os.path.join(scene_dir, f"Camera_{viewY:02d}_{viewX:02d}_rgbd.png")
                depth_path = os.path.join(scene_dir, f"Camera_{viewY:02d}_{viewX:02d}_norm_depth.png")
                
                img = cv2.imread(rgb_path, -1)[..., :3]
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                # if img.shape[2] > 3:
                #     # img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
                #     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = self.normalize(img)
                img = torch.from_numpy(img)

                depth = cv2.imread(depth_path, -1)
                # depth = (1 - self.normalize(depth)) ** 3
                depth = 1 - self.normalize(depth)
                diopter = 1 - depth
                diopter = torch.from_numpy(diopter)

                rbgd = torch.cat([img, diopter.unsqueeze(-1)], dim=-1).permute(2, 0, 1)

                # 将 rbgd 按 CHW 格式 pad 到目标尺寸 (H, W)
                rbgd = pad2targetsize(rbgd, H, W)
                # rgbd = resize_crop(rbgd, (H, W), "CHW", "C")

                rgbd_scene[v_idx] = rbgd

            self.rgbd[scene] = rgbd_scene
        print(f"Data loaded from {data_dir}.")

    def __len__(self):
        if self.fullColor:
            return self.num_scene
        else:
            return self.num_scene*3

    def __getitem__(self, index):
        if self.fullColor:
            scene = self.scenes_list[index]
            rgbd_scene_inputs = self.rgbd[scene][[self.totalReadView_list.index(value) for value in self.inputView_list], ...]
            rgb_scene_supervision = self.rgbd[scene][[self.totalReadView_list.index(value) for value in self.supervisionView_list], :3, ...]

            if self.transform:
                if torch.rand(1) > 0.5:
                    rgbd_scene_inputs = torchvision.transforms.v2.functional.horizontal_flip(rgbd_scene_inputs)
                    rgb_scene_supervision = torchvision.transforms.v2.functional.horizontal_flip(rgb_scene_supervision)

                if torch.rand(1) > 0.5:
                    rgbd_scene_inputs = torchvision.transforms.v2.functional.vertical_flip(rgbd_scene_inputs)
                    rgb_scene_supervision = torchvision.transforms.v2.functional.vertical_flip(rgb_scene_supervision)

            if self.return_scene:
                return rgbd_scene_inputs, rgb_scene_supervision, scene
            else:
                return rgbd_scene_inputs, rgb_scene_supervision
        else:
            index = index // 3
            channel = index % 3
            scene = self.scenes_list[index]
            rgbd_scene_inputs = self.rgbd[scene][[self.totalReadView_list.index(value) for value in self.inputView_list], ...][:, [channel, 3], ...]
            rgb_scene_supervision = self.rgbd[scene][[self.totalReadView_list.index(value) for value in self.supervisionView_list], ...][:, channel, ...]

            if self.transform:
                if torch.rand(1) > 0.5:
                    rgbd_scene_inputs = torchvision.transforms.v2.functional.horizontal_flip(rgbd_scene_inputs)
                    rgb_scene_supervision = torchvision.transforms.v2.functional.horizontal_flip(rgb_scene_supervision)

                if torch.rand(1) > 0.5:
                    rgbd_scene_inputs = torchvision.transforms.v2.functional.vertical_flip(rgbd_scene_inputs)
                    rgb_scene_supervision = torchvision.transforms.v2.functional.vertical_flip(rgb_scene_supervision)

            if self.return_scene:
                return rgbd_scene_inputs, rgb_scene_supervision, scene
            else:
                return rgbd_scene_inputs, rgb_scene_supervision

    def normalize(self, data):
        # based on the data type (uint16 or uint8) to normalize to 0-1
        if data.dtype == np.uint16:
            data = data / 65535.0
        elif data.dtype == np.uint8:
            data = data / 255.0
        else:
            raise ValueError(f"Unsupported image dtype: {data.dtype}")

        return data

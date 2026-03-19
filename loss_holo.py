import torch
import torch.nn as nn
from util import log10, calImageGradients, sobel_operator, RENORM_SCALE, crop
import torch.nn.functional as F

class log_l2:
    def __init__(self):
        self.fs_weight = None

    def __call__(self, predictions, labels, criterion=nn.MSELoss, sample_fraction=1):
        predictions_sampled = predictions
        labels_sampled = labels

        N = predictions.size(0)
        D = predictions.size(1)

        if 1 > sample_fraction > 0:
            # Determine the number of samples to select
            num_samples = int(D * sample_fraction)

            # Generate random indices
            indices = torch.randperm(D)[:num_samples]

            # Select the sampled predictions and labels
            predictions_sampled = predictions[:, indices, :, :, :]
            labels_sampled = labels[:, indices, :, :, :]

        # Image PSNR
        mse_intensity = torch.mean(torch.square(labels_sampled - predictions_sampled), dim=(-1, -2, -3))  # ND111
        psnr_intensity = 20 * log10(RENORM_SCALE) - 10 * log10(mse_intensity)  # ND111

        # if self.fs_weight is None:
        #     self.fs_weight = torch.ones((N, int(D * sample_fraction), 1, 1, 1), device=predictions.device)  # Initialize weights  ND111

        # Update weights based on PSNR values
        # self.fs_weight = torch.clamp(self.fs_weight * 0.5 + 0.5 * psnr_intensity.mean()/psnr_intensity, 0.1, 10.0)   # ND111
        # psnr_intensity = psnr_intensity * self.fs_weight.detach()    # ND111
        psnr_intensity_mean = torch.mean(psnr_intensity)  # 1

        # Image Gradient PSNR
        labels_dx, labels_dy = calImageGradients(labels_sampled)
        preds_dx, preds_dy = calImageGradients(predictions_sampled)
        # labels_dx, labels_dy = sobel_operator(labels_sampled)
        # preds_dx, preds_dy = sobel_operator(predictions_sampled)
        rmse_grad_x = criterion(labels_dx, preds_dx)
        rmse_grad_y = criterion(labels_dy, preds_dy)
        psnr_grad_x = -20 * log10(RENORM_SCALE) + 10 * log10(rmse_grad_x)
        psnr_grad_y = -20 * log10(RENORM_SCALE) + 10 * log10(rmse_grad_y)

        loss = -psnr_intensity_mean + 0.5 * (psnr_grad_x + psnr_grad_y)
        # loss = -psnr_intensity_mean
        # loss = torch.mean(mse_intensity) + 0.5 * (rmse_grad_x + rmse_grad_y)

        return loss, psnr_intensity_mean
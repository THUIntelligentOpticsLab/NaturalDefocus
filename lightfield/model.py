import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Model Definition ---
class DeepFocusModel(nn.Module):
    def __init__(self, input_dim, output_dim, interleave_rate=1, renormalize_input=True, renorm_scale=1.0,
                 weight_var_scale=0.25, bias_stddev=0.01):
        super(DeepFocusModel, self).__init__()
        self.L = 12
        self.fw_constant = 3
        self.fnum_constant = 128
        self.interleave_rate = interleave_rate
        self.output_dim = output_dim
        self.input_dim = input_dim
        self.renormalize_input = renormalize_input
        self.renorm_scale = renorm_scale

        self.fw = [self.fw_constant] * self.L
        self.fnum = [self.fnum_constant] * (self.L - 1) + [self.output_dim * (self.interleave_rate ** 2)]

        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for i in range(self.L):
            if i == 0:
                in_dim = self.input_dim * (self.interleave_rate ** 2)
            else:
                in_dim = self.fnum[i - 1]

            out_dim = self.fnum[i]

            conv = nn.Conv2d(in_dim, out_dim, kernel_size=self.fw[i], padding=self.fw[i] // 2)
            nn.init.xavier_uniform_(conv.weight, gain=weight_var_scale)
            nn.init.normal_(conv.bias, std=bias_stddev)

            self.layers.append(conv)
            self.batch_norms.append(nn.BatchNorm2d(out_dim))

    def forward(self, x):
        x = self.interleave(self.interleave_rate, x)

        if self.renormalize_input:
            x = (x - 0.5 * self.renorm_scale)

        prev_layers = [x] + [None] * (self.L - 1)

        for i in range(self.L):
            if i == 0:
                input_layer = x
            elif (i < 3) or (i % 2 == 0):
                input_layer = prev_layers[i - 1]
            else:
                input_layer = prev_layers[i - 1] + prev_layers[i - 3]

            if i == self.L - 1:
                out = self.layers[i](input_layer)
                # out = self.batch_norms[i](out)
                out = torch.tanh(out)
                pass
            else:
                out = self.layers[i](input_layer)
                out = self.batch_norms[i](out)
                out = F.elu(out)

            prev_layers[i] = out

        out = 0.5 + 0.5 * out
        out = self.deinterleave(self.interleave_rate, out)

        return out

    def deinterleave(self, rate, x):
        if rate == 1:
            return x
        else:
            return F.pixel_shuffle(x, rate)

    def interleave(self, rate, x):
        if rate == 1:
            return x
        else:
            return F.pixel_unshuffle(x, rate)
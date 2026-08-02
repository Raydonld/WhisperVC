from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import remove_weight_norm, weight_norm

from .utils import get_padding, init_weights


LRELU_SLOPE = 0.1


class ResBlock1(torch.nn.Module):
    def __init__(self, config, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.h = config
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=value,
                        padding=get_padding(kernel_size, value),
                    )
                )
                for value in dilation
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1))
                )
                for _ in dilation
            ]
        )
        self.convs1.apply(init_weights)
        self.convs2.apply(init_weights)

    def forward(self, inputs):
        output = inputs
        for conv1, conv2 in zip(self.convs1, self.convs2):
            residual = conv1(F.leaky_relu(output, LRELU_SLOPE))
            residual = conv2(F.leaky_relu(residual, LRELU_SLOPE))
            output = residual + output
        return output

    def remove_weight_norm(self):
        for layer in self.convs1:
            remove_weight_norm(layer)
        for layer in self.convs2:
            remove_weight_norm(layer)


class ResBlock2(torch.nn.Module):
    def __init__(self, config, channels, kernel_size=3, dilation=(1, 3)):
        super().__init__()
        self.h = config
        self.convs = nn.ModuleList(
            [
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=value,
                        padding=get_padding(kernel_size, value),
                    )
                )
                for value in dilation
            ]
        )
        self.convs.apply(init_weights)

    def forward(self, inputs):
        output = inputs
        for conv in self.convs:
            output = conv(F.leaky_relu(output, LRELU_SLOPE)) + output
        return output

    def remove_weight_norm(self):
        for layer in self.convs:
            remove_weight_norm(layer)


class Generator(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.h = config
        self.num_kernels = len(config.resblock_kernel_sizes)
        self.num_upsamples = len(config.upsample_rates)
        self.conv_pre = weight_norm(Conv1d(80, config.upsample_initial_channel, 7, 1, padding=3))
        block_type = ResBlock1 if config.resblock == "1" else ResBlock2
        self.ups = nn.ModuleList(
            [
                weight_norm(
                    ConvTranspose1d(
                        config.upsample_initial_channel // (2**index),
                        config.upsample_initial_channel // (2 ** (index + 1)),
                        kernel,
                        rate,
                        padding=(kernel - rate) // 2,
                    )
                )
                for index, (rate, kernel) in enumerate(
                    zip(config.upsample_rates, config.upsample_kernel_sizes)
                )
            ]
        )
        self.resblocks = nn.ModuleList()
        for index in range(len(self.ups)):
            channels = config.upsample_initial_channel // (2 ** (index + 1))
            for kernel, dilation in zip(config.resblock_kernel_sizes, config.resblock_dilation_sizes):
                self.resblocks.append(block_type(config, channels, kernel, dilation))
        self.conv_post = weight_norm(Conv1d(channels, 1, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

    def forward(self, inputs):
        output = self.conv_pre(inputs)
        for index, upsample in enumerate(self.ups):
            output = upsample(F.leaky_relu(output, LRELU_SLOPE))
            block_output = sum(
                self.resblocks[index * self.num_kernels + offset](output)
                for offset in range(self.num_kernels)
            )
            output = block_output / self.num_kernels
        output = self.conv_post(F.leaky_relu(output))
        return torch.tanh(output)

    def remove_weight_norm(self):
        for layer in self.ups:
            remove_weight_norm(layer)
        for layer in self.resblocks:
            layer.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)

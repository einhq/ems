# RRDBNet, the network of Wang et al., "ESRGAN: Enhanced Super-Resolution Generative Adversarial
# Networks" (2018), which Real-ESRGAN trains again, after its authors' code (Apache-2.0):
# XPixelGroup/BasicSR, basicsr/archs/rrdbnet_arch.py, rewritten with only what enlarging four times
# takes. The parameters keep their names, so the published weights load strictly. Used by upscale.py.

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

FEATURES, GROWTH, BLOCKS = 64, 32, 23


def conv(inputs: int, outputs: int) -> nn.Conv2d:
    return nn.Conv2d(inputs, outputs, 3, 1, 1)


class ResidualDenseBlock(nn.Module):
    """Five convolutions, each shown what all before it made, whose last is a change to the input."""

    def __init__(self):
        super().__init__()
        self.conv1 = conv(FEATURES, GROWTH)
        self.conv2 = conv(FEATURES + GROWTH, GROWTH)
        self.conv3 = conv(FEATURES + 2 * GROWTH, GROWTH)
        self.conv4 = conv(FEATURES + 3 * GROWTH, GROWTH)
        self.conv5 = conv(FEATURES + 4 * GROWTH, FEATURES)

    def forward(self, x):
        made = [x]
        for layer in (self.conv1, self.conv2, self.conv3, self.conv4):
            made.append(F.leaky_relu(layer(torch.cat(made, 1)), 0.2))
        return x + 0.2 * self.conv5(torch.cat(made, 1))


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = ResidualDenseBlock(), ResidualDenseBlock(), ResidualDenseBlock()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class RRDBNet(nn.Module):
    """RGB in 0..1, of any size, to the same four times as wide and high."""

    def __init__(self):
        super().__init__()
        self.conv_first = conv(3, FEATURES)
        self.body = nn.Sequential(*[RRDB() for _ in range(BLOCKS)])
        self.conv_body = conv(FEATURES, FEATURES)
        self.conv_up1 = conv(FEATURES, FEATURES)
        self.conv_up2 = conv(FEATURES, FEATURES)
        self.conv_hr = conv(FEATURES, FEATURES)
        self.conv_last = conv(FEATURES, 3)

    def forward(self, x):
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        for layer in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(layer(F.interpolate(x, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), 0.2))

# DDColor, the colourizing network of Kang et al., "DDColor: Towards Photo-Realistic Image
# Colorization via Dual Decoders" (ICCV 2023), after its authors' code (Apache-2.0):
# piddnad/DDColor at 2adb63f2656ac41cbdf7b894cddd94121a3faf13, ddcolor/model.py and
# basicsr/archs/ddcolor_arch_utils/, rewritten as one file with only what inference takes. The
# parameters keep their names, so the published weights load strictly. Used by colorize.py.
#
# Those files adapt others' work: the encoder is ConvNeXt (MIT, Copyright (c) Meta Platforms, Inc.
# and affiliates), the position encoding DETR's (Apache-2.0, Copyright (c) Facebook, Inc. and its
# affiliates), the transformer's layers Mask2Former's (MIT, Copyright (c) 2022 Meta, Inc.), and the
# upsampling blocks DeOldify's (MIT, Copyright (c) 2018 Jason Antic) and fastai's (Apache-2.0).

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm

# The encoder's blocks a stage and channels a stage, by the size its authors give it.
ENCODERS = {"tiny": ((3, 3, 9, 3), (96, 192, 384, 768)), "large": ((3, 3, 27, 3), (192, 384, 768, 1536))}


class ChannelNorm(nn.Module):
    """Layer normalisation over the channels of (N, C, H, W)."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        centred = x - x.mean(1, keepdim=True)
        x = centred / torch.sqrt(centred.pow(2).mean(1, keepdim=True) + 1e-6)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = self.norm(self.dwconv(x).permute(0, 2, 3, 1))
        y = self.gamma * self.pwconv2(F.gelu(self.pwconv1(y)))
        return x + y.permute(0, 3, 1, 2)


class ConvNeXt(nn.Module):
    """The encoder: what each of its four stages answers, normalised."""

    def __init__(self, depths, dims):
        super().__init__()
        self.downsample_layers = nn.ModuleList([nn.Sequential(nn.Conv2d(3, dims[0], kernel_size=4, stride=4), ChannelNorm(dims[0]))])
        for before, after in zip(dims, dims[1:]):
            self.downsample_layers.append(nn.Sequential(ChannelNorm(before), nn.Conv2d(before, after, kernel_size=2, stride=2)))
        self.stages = nn.ModuleList([nn.Sequential(*[Block(dim) for _ in range(depth)]) for depth, dim in zip(depths, dims)])
        for index, dim in enumerate(dims):
            self.add_module(f"norm{index}", ChannelNorm(dim))
        # The classifier's, which the weights hold and colouring does not use.
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)

    def forward(self, x):
        features = []
        for index, (down, stage) in enumerate(zip(self.downsample_layers, self.stages)):
            x = stage(down(x))
            features.append(getattr(self, f"norm{index}")(x))
        return features


class Encoder(nn.Module):
    def __init__(self, depths, dims):
        super().__init__()
        self.arch = ConvNeXt(depths, dims)

    def forward(self, x):
        return self.arch(x)


class Shuffle(nn.Module):
    """`scale` times larger by shuffling channels into pixels, softened against a checkerboard."""

    def __init__(self, before, after, scale, batch_norm):
        super().__init__()
        conv = spectral_norm(nn.Conv2d(before, after * scale**2, kernel_size=1, bias=not batch_norm))
        self.conv = nn.Sequential(conv, nn.BatchNorm2d(after * scale**2)) if batch_norm else nn.Sequential(conv)
        self.shuf = nn.PixelShuffle(scale)

    def forward(self, x):
        x = self.shuf(F.relu(self.conv(x)))
        return F.avg_pool2d(F.pad(x, (1, 0, 1, 0), mode="replicate"), 2, stride=1)


class UnetBlock(nn.Module):
    """A stage of the pixel decoder: twice as large, joined with the encoder's stage of that size."""

    def __init__(self, before, skipped, after):
        super().__init__()
        self.shuf = Shuffle(before, after, 2, batch_norm=True)
        self.bn = nn.BatchNorm2d(skipped)
        conv = spectral_norm(nn.Conv2d(after + skipped, after, kernel_size=3, padding=1, bias=False))
        self.conv = nn.Sequential(conv, nn.ReLU(), nn.BatchNorm2d(after))

    def forward(self, x, skip):
        return self.conv(F.relu(torch.cat([self.shuf(x), self.bn(skip)], dim=1)))


def position_encoding(x, half=128):
    """Sines and cosines of where each cell of (N, C, H, W) lies, `half` channels a direction."""
    height, width = x.shape[-2:]
    steps = 10000 ** (2 * (torch.arange(half, dtype=torch.float32, device=x.device) // 2) / half)

    def waves(count):
        at = torch.arange(1, count + 1, dtype=torch.float32, device=x.device) / (count + 1e-6) * 2 * math.pi
        angles = at[:, None] / steps
        return torch.stack((angles[:, 0::2].sin(), angles[:, 1::2].cos()), dim=2).flatten(1)

    rows, columns = waves(height)[:, None].expand(-1, width, -1), waves(width)[None].expand(height, -1, -1)
    return torch.cat((rows, columns), dim=2).flatten(0, 1)[:, None]


class SelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, embed):
        asked = x + embed
        return self.norm(x + self.self_attn(asked, asked, x, need_weights=False)[0])


class CrossAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(dim, heads)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, embed, memory, position):
        return self.norm(x + self.multihead_attn(x + embed, memory + position, memory, need_weights=False)[0])


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.linear1 = nn.Linear(dim, hidden)
        self.linear2 = nn.Linear(hidden, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.linear2(F.relu(self.linear1(x))))


class MLP(nn.Module):
    def __init__(self, dim, layers):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layers)])

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


class ColorDecoder(nn.Module):
    """The colour queries, worked out from the pixel decoder's stages in turn, laid over its last."""

    def __init__(self, channels=(512, 512, 256), dim=256, queries=100, heads=8, layers=9):
        super().__init__()
        self.query_feat = nn.Embedding(queries, dim)
        self.query_embed = nn.Embedding(queries, dim)
        self.level_embed = nn.Embedding(len(channels), dim)
        self.input_proj = nn.ModuleList([nn.Conv2d(count, dim, kernel_size=1) for count in channels])
        self.transformer_self_attention_layers = nn.ModuleList([SelfAttention(dim, heads) for _ in range(layers)])
        self.transformer_cross_attention_layers = nn.ModuleList([CrossAttention(dim, heads) for _ in range(layers)])
        self.transformer_ffn_layers = nn.ModuleList([FeedForward(dim, 2048) for _ in range(layers)])
        self.decoder_norm = nn.LayerNorm(dim)
        self.color_embed = MLP(dim, 3)

    def forward(self, stages, pixels):
        memories = [
            (project(stage).flatten(2) + level[None, :, None]).permute(2, 0, 1)
            for stage, project, level in zip(stages, self.input_proj, self.level_embed.weight)
        ]
        positions = [position_encoding(stage) for stage in stages]
        embed = self.query_embed.weight[:, None].expand(-1, pixels.shape[0], -1)
        x = self.query_feat.weight[:, None].expand(-1, pixels.shape[0], -1)
        layers = zip(self.transformer_cross_attention_layers, self.transformer_self_attention_layers, self.transformer_ffn_layers)
        for index, (cross, own, feed) in enumerate(layers):
            level = index % len(stages)
            x = feed(own(cross(x, embed, memories[level], positions[level]), embed))
        colours = self.color_embed(self.decoder_norm(x).transpose(0, 1))
        return torch.einsum("bqc,bchw->bqhw", colours, pixels)


class Decoder(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.layers = nn.ModuleList([UnetBlock(dims[3], dims[2], 512), UnetBlock(512, dims[1], 512), UnetBlock(512, dims[0], 256)])
        self.last_shuf = Shuffle(256, 256, 4, batch_norm=False)
        self.color_decoder = ColorDecoder()

    def forward(self, features):
        stages, x = [], features[3]
        for layer, skip in zip(self.layers, (features[2], features[1], features[0])):
            x = layer(x, skip)
            stages.append(x)
        return self.color_decoder(stages, self.last_shuf(x))


class DDColor(nn.Module):
    """Grey pictures as RGB in 0..1, (N, 3, H, W) with sides a multiple of 32, to the a and b of
    CIELAB, (N, 2, H, W)."""

    def __init__(self, size="large"):
        super().__init__()
        depths, dims = ENCODERS[size]
        self.encoder = Encoder(depths, dims)
        self.decoder = Decoder(dims)
        self.refine_net = nn.Sequential(nn.Sequential(spectral_norm(nn.Conv2d(103, 2, kernel_size=1))))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.refine_net(torch.cat([self.decoder(self.encoder(x)), x], dim=1))

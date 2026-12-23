"""Enlarging: a small picture in, the same picture two or four times as wide and high out.

The model is Real-ESRGAN's RealESRNet_x4plus (Wang et al., BSD-3-Clause), the network of rrdbnet.py
with its authors' weights from the v0.1.1 release, loaded as plain tensors. It is the one of theirs
trained for fidelity, on the difference from the true picture alone: it firms up edges and clears
JPEG's blocks, and leaves soft what the small picture does not hold, faces included. It takes RGB in
0..1; a grey picture is shown to it as three equal channels.

It is nearer the true picture than smooth scaling for a JPEG, whose losses it clears; for a picture
shrunk without loss it is not.

A picture goes through it in tiles of at most TILE pixels a side, of which the outer MARGIN pixels
are only to look at, their answer dropped, which bounds what it holds on the card whatever the
picture's size. float32 on the card and on the CPU alike.
"""

from __future__ import annotations

# How much larger the model's answer is.
FACTOR = 4
TILE = 256
MARGIN = 24
# The longest side enlarged: past it a picture is no small one, and its enlargement fills no screen better.
MAX_SIDE = 2048


def tiles(height: int, width: int):
    """`(core, shown)` boxes, `(y0, y1, x0, x1)` each: the cores share out a picture of that size,
    and each is shown with MARGIN pixels of the picture around it."""
    core = TILE - 2 * MARGIN
    for y in range(0, height, core):
        for x in range(0, width, core):
            shown = (max(y - MARGIN, 0), min(y + core + MARGIN, height), max(x - MARGIN, 0), min(x + core + MARGIN, width))
            yield (y, min(y + core, height), x, min(x + core, width)), shown


class Upscaler:
    def __init__(self, path: str, device: str):
        import torch
        from rrdbnet import RRDBNet

        self.torch = torch
        self.device = device
        model = RRDBNet()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["params_ema"], strict=True)
        self.model = model.to(device).eval()

    def run(self, rgb):
        """`rgb` (height × width × 3, float32 in 0..1) at FACTOR times its size, in the same range."""
        torch = self.torch
        with torch.inference_mode():
            tile = torch.from_numpy(rgb.transpose(2, 0, 1).copy())[None].to(self.device)
            return self.model(tile)[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()

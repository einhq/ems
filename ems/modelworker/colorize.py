"""Colourizing: a grey picture in, the colours a model guesses for it out.

The model is DDColor (Kang et al., Apache-2.0), the network of ddcolor.py with its authors' weights
`ddcolor_modelscope`, loaded as plain tensors. It is shown the whole picture's lightness, squeezed
to SIDE pixels square as it was trained, and answers the a and b of CIELAB for it. Those are
stretched back over the picture, whose own lightness is kept at full size: every edge, face and
grain is the photograph's, and only the colours are the model's.
"""

from __future__ import annotations

SIDE = 512
# Rows of the picture converted at a time, which bounds what a large scan takes as floats.
BAND = 1024


def lightness(rgb):
    """CIELAB's lightness, 0..100, of `rgb` (height × width × 3, float32 in 0..1)."""
    import cv2

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0]


def coloured(rgb, ab, strength: float):
    """`rgb` with its own lightness and the colours `ab` (height × width × 2), blended with the
    colours it has by `strength` (1 is all the model's); the same shape and range."""
    import cv2
    import numpy as np

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 1:] += strength * (ab - lab[:, :, 1:])
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)


class Colorizer:
    def __init__(self, path: str, device: str):
        import torch
        from ddcolor import DDColor

        self.torch = torch
        self.device = device
        model = DDColor("large")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.model = model.to(device).eval()

    def run(self, light):
        """The a and b (SIDE × SIDE × 2, float32) for `light`, a picture's lightness SIDE pixels
        square."""
        import cv2
        import numpy as np

        torch = self.torch
        grey = cv2.cvtColor(np.dstack([light, np.zeros_like(light), np.zeros_like(light)]), cv2.COLOR_LAB2RGB)
        with torch.inference_mode():
            shown = torch.from_numpy(grey.transpose(2, 0, 1).copy())[None].to(self.device)
            return self.model(shown)[0].permute(1, 2, 0).float().cpu().numpy()

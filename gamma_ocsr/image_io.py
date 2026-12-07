"""Isotropic Native-Aspect Image Preprocessing & Chem-Count Feature Extraction for ODAN-OCSR."""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageOps
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def isotropic_pad_to_canvas(
    pil_img: Image.Image,
    canvas_h: int = 512,
    canvas_w: int = 640,
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[float, float, float, float]]:
    """Resize `pil_img` isotropically (ZERO aspect distortion!) into top-left of `(canvas_h, canvas_w)` (multiples of 16).

    Returns:
      - `tensor`: `(3, canvas_h, canvas_w)` normalized float32 tensor
      - `valid_grid_hw`: `(valid_h // 16, valid_w // 16)` active non-padded grid tokens
      - `coord_transform`: `(scale_x, scale_y)` mapping original `[0, 1]` crop coords into `[0, 1]` valid region
        (Note: since isotropic resize without centering maps `[0, W_orig] -> [0, valid_w]` and `Fourier2DPosEmbed`
         normalizes by `valid_grid_hw`, original normalized crop coords `(x/W_orig, y/H_orig)` stay IDENTICAL in `[0, 1]^2`!)
    """
    assert canvas_h % 16 == 0 and canvas_w % 16 == 0
    im = pil_img.convert("RGB")
    w, h = im.size
    scale = min(canvas_w / max(1, w), canvas_h / max(1, h))
    nw = max(16, min(canvas_w, int(round(w * scale))))
    nh = max(16, min(canvas_h, int(round(h * scale))))

    resized = im.resize((nw, nh), Image.Resampling.BICUBIC)
    # Round active valid region up to nearest multiple of 16
    vh16 = min(canvas_h // 16, max(1, math.ceil(nh / 16)))
    vw16 = min(canvas_w // 16, max(1, math.ceil(nw / 16)))

    # Place at top-left `(0, 0)` of white `(canvas_w, canvas_h)` canvas so active region is `[:vh16*16, :vw16*16]`!
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    canvas.paste(resized, (0, 0))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    ten = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    # Adjust normalized coords slightly for rounding `(nw, nh)` up to `(vw16*16, vh16*16)`
    rx = nw / float(vw16 * 16)
    ry = nh / float(vh16 * 16)
    return ten, (vh16, vw16), (rx, ry, float(vw16 * 16), float(vh16 * 16))


def isotropic_pad_to_uint8(
    pil_img: Image.Image,
    canvas_h: int = 448,
    canvas_w: int = 576,
    out_buf: np.ndarray | None = None,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[float, float, float, float]]:
    """Fast CPU isotropic BICUBIC pad returning `(H, W, 3)` `uint8` array (exact training geometry, 0 float32 allocs).

    Using `uint8` NHWC cuts CPU memory & PCIe H2D traffic by `4x` vs `float32` CHW and converts to
    `torch.channels_last` on GPU with zero transpose copy via `normalize_uint8_batch_gpu`.
    """
    assert canvas_h % 16 == 0 and canvas_w % 16 == 0
    im = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    w, h = im.size
    scale = min(canvas_w / max(1, w), canvas_h / max(1, h))
    nw = max(16, min(canvas_w, int(round(w * scale))))
    nh = max(16, min(canvas_h, int(round(h * scale))))

    resized = im if (nw == w and nh == h) else im.resize((nw, nh), Image.Resampling.BICUBIC)
    vh16 = min(canvas_h // 16, max(1, math.ceil(nh / 16)))
    vw16 = min(canvas_w // 16, max(1, math.ceil(nw / 16)))

    if out_buf is None:
        arr = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
    else:
        arr = out_buf
        if nh < canvas_h:
            arr[nh:, :, :] = 255
        if nw < canvas_w:
            arr[:nh, nw:, :] = 255
    arr[:nh, :nw, :] = np.asarray(resized, dtype=np.uint8)

    rx = nw / float(vw16 * 16)
    ry = nh / float(vh16 * 16)
    return arr, (vh16, vw16), (rx, ry, float(vw16 * 16), float(vh16 * 16))


_GPU_NORM_CACHE: dict[Tuple[str, int | None, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def normalize_uint8_batch_gpu(
    u8_nhwc: torch.Tensor,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    channels_last: bool = True,
) -> torch.Tensor:
    """Transfer `(B, H, W, 3)` `uint8` tensor to `device` and apply fused ImageNet normalization.

    Permuting `(B, H, W, 3) -> (B, 3, H, W)` preserves NHWC strides (`torch.channels_last`) with zero copy!
    """
    dev = torch.device(device)
    t_u8 = u8_nhwc.to(dev, non_blocking=True)
    # `(B, H, W, 3).permute(0, 3, 1, 2)` is already natively `channels_last` contiguous!
    # Normalize in `float32` before casting to `dtype` for bit-exact parity with `isotropic_pad_to_canvas(...).to(dtype)`.
    t_f = t_u8.permute(0, 3, 1, 2).float()
    key = (dev.type, dev.index, torch.float32)
    cached = _GPU_NORM_CACHE.get(key)
    if cached is None:
        inv_s = torch.tensor([1.0 / (255.0 * s) for s in IMAGENET_STD], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        bias = torch.tensor([-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        cached = (inv_s, bias)
        _GPU_NORM_CACHE[key] = cached
    inv_s, bias = cached
    t_f.mul_(inv_s).add_(bias)
    t = t_f if dtype == torch.float32 else t_f.to(dtype=dtype)
    if channels_last and not t.is_contiguous(memory_format=torch.channels_last):
        t = t.contiguous(memory_format=torch.channels_last)
    elif not channels_last and not t.is_contiguous():
        t = t.contiguous()
    return t

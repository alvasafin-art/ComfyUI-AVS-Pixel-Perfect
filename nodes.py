from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .pixel_perfect import restore_rgb8


FRAME_TYPE = "AVS_PIXEL_PERFECT_FRAME"
CATEGORY = "AVS/Pixel Perfect"


@dataclass(frozen=True)
class PixelPerfectFrame:
    source: torch.Tensor
    left: int
    top: int
    width: int
    height: int


def _validate_image(image):
    if image.ndim != 4 or image.shape[-1] != 3 or min(image.shape[:3]) <= 0:
        raise ValueError("AVS Pixel Perfect expects a non-empty RGB IMAGE batch.")


class AVSPixelPerfectPrepare:
    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("IMAGE", FRAME_TYPE, "INT", "INT")
    RETURN_NAMES = ("image", "frame", "width", "height")
    DESCRIPTION = "Repeat the outermost pixels to fit a multiple of 32 at the original scale."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}}

    def prepare(self, image):
        _validate_image(image)
        _, height, width, _ = image.shape
        extra_w, extra_h = (-width) % 32, (-height) % 32
        left, top = extra_w // 2, extra_h // 2
        frame = PixelPerfectFrame(image, left, top, width + extra_w, height + extra_h)
        if extra_w or extra_h:
            image = F.pad(image.movedim(-1, 1), (left, extra_w - left, top, extra_h - top),
                          mode="replicate").movedim(1, -1).contiguous()
        return image, frame, frame.width, frame.height


class AVSPixelPerfectRestore:
    CATEGORY = CATEGORY
    FUNCTION = "restore"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    DESCRIPTION = "Crop to the original size and automatically restore unchanged details."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "frame": (FRAME_TYPE,)}}

    def restore(self, image, frame):
        _validate_image(image)
        _, height, width, _ = image.shape
        if (width, height) != (frame.width, frame.height):
            raise ValueError(
                f"AVS Pixel Perfect received {width} × {height}, expected "
                f"{frame.width} × {frame.height}. Connect the decoded image at Prepare's size."
            )
        source_count, original_h, original_w, _ = frame.source.shape
        if source_count not in (1, len(image)):
            raise ValueError("AVS Pixel Perfect needs one source for the batch or one source per result.")

        cropped = image[:, frame.top:frame.top + original_h, frame.left:frame.left + original_w]
        source = frame.source.detach().to(device="cpu", dtype=torch.float32)
        cropped = cropped.detach().to(device="cpu", dtype=torch.float32)
        outputs = []
        for i, generated in enumerate(cropped):
            original = source[0 if source_count == 1 else i]
            rgb8, restored = restore_rgb8(_rgb8(original), _rgb8(generated))
            output = torch.from_numpy(np.ascontiguousarray(rgb8)).to(torch.float32) / 255
            outputs.append(torch.where(torch.from_numpy(restored)[..., None], original, output))
        return (torch.stack(outputs).to(image.device),)


def _rgb8(image):
    # ComfyUI's Save Image uses this conversion before writing model results to PNG.
    return np.clip(image.numpy() * 255.0, 0, 255).astype(np.uint8)

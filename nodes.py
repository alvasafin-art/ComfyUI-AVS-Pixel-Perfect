from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from tempfile import NamedTemporaryFile

import folder_paths
import numpy as np
import torch
import torch.nn.functional as F

from .pixel_perfect import DEFAULT_FEATHER, restore_rgb8


FRAME_TYPE = "AVS_PIXEL_PERFECT_FRAME"
CATEGORY = "AVS/Pixel Perfect"


@dataclass(frozen=True)
class PixelPerfectFrame:
    source: torch.Tensor
    left: int
    top: int
    width: int
    height: int
    prepare_id: str | None = None
    previous: torch.Tensor | None = None


def _history_path(extra_pnginfo, prepare_id):
    workflow_id = ((extra_pnginfo or {}).get("workflow") or {}).get("id")
    if not isinstance(workflow_id, str) or not workflow_id or prepare_id is None:
        return None
    key = blake2b(f"{workflow_id}\0{prepare_id}".encode(), digest_size=20).hexdigest()
    return Path(folder_paths.get_temp_directory()) / "avs-pixel-perfect" / f"{key}.npz"


def _source_id(image):
    pixels = image.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    digest = blake2b(str(pixels.shape).encode(), digest_size=20)
    digest.update(memoryview(pixels).cast("B"))
    return digest.hexdigest()


def _load_previous(path, source):
    if path is not None and path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["source_id"].item() == _source_id(source):
                return torch.from_numpy(saved["image"])
    return None


def _save_previous(path, source, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with temporary_path.open("wb") as file:
            np.savez(file, source_id=_source_id(source), image=image.numpy())
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _validate_image(image):
    if image.ndim != 4 or image.shape[-1] != 3 or min(image.shape[:3]) <= 0:
        raise ValueError("AVS Pixel Perfect expects a non-empty RGB IMAGE batch.")


class AVSPixelPerfectPrepare:
    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("IMAGE", FRAME_TYPE, "INT", "INT")
    RETURN_NAMES = ("image", "frame", "width", "height")
    DESCRIPTION = "Pad to a multiple of 32. Optionally continue from the last restored image in this workflow."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {"continue_from_last": ("BOOLEAN", {"default": False})},
            "hidden": {"unique_id": "UNIQUE_ID", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    @classmethod
    def IS_CHANGED(cls, continue_from_last=False, **kwargs):
        # A completed Restore changes the next run's input without changing any wire.
        # Linked inputs are unresolved during fingerprinting, so refresh those runs too.
        return False if continue_from_last is False else float("nan")

    def prepare(self, image, continue_from_last=False, unique_id=None, extra_pnginfo=None):
        _validate_image(image)
        _, height, width, _ = image.shape
        extra_w, extra_h = (-width) % 32, (-height) % 32
        left, top = extra_w // 2, extra_h // 2
        previous = None
        if continue_from_last:
            path = _history_path(extra_pnginfo, unique_id)
            if path is None:
                raise ValueError(
                    "AVS Pixel Perfect continuation needs a workflow ID. Save the workflow "
                    "or provide extra_pnginfo.workflow.id in the API request."
                )
            previous = _load_previous(path, image)
        frame = PixelPerfectFrame(image, left, top, width + extra_w, height + extra_h, unique_id, previous)
        if previous is not None:
            image = previous.to(image)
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
        return {
            "required": {"image": ("IMAGE",), "frame": (FRAME_TYPE,)},
            "optional": {"feather_px": ("INT", {"default": DEFAULT_FEATHER, "min": 0, "max": 256})},
            "hidden": {"extra_pnginfo": "EXTRA_PNGINFO"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Record the current result even if the upstream generation was served from cache.
        return float("nan")

    def restore(self, image, frame, feather_px=DEFAULT_FEATHER, extra_pnginfo=None):
        _validate_image(image)
        _, height, width, _ = image.shape
        if (width, height) != (frame.width, frame.height):
            raise ValueError(
                f"AVS Pixel Perfect received {width} × {height}, expected "
                f"{frame.width} × {frame.height}. Connect the decoded image at Prepare's size."
            )
        base = frame.previous if frame.previous is not None else frame.source
        base_count, original_h, original_w, _ = base.shape
        if base_count not in (1, len(image)):
            raise ValueError("AVS Pixel Perfect needs one source for the batch or one source per result.")

        cropped = image[:, frame.top:frame.top + original_h, frame.left:frame.left + original_w]
        base = base.detach().to(device="cpu", dtype=torch.float32)
        cropped = cropped.detach().to(device="cpu", dtype=torch.float32)
        outputs = []
        for i, generated in enumerate(cropped):
            reference = base[0 if base_count == 1 else i]
            rgb8, restored = restore_rgb8(_rgb8(reference), _rgb8(generated), feather_px)
            output = torch.from_numpy(np.ascontiguousarray(rgb8)).to(torch.float32) / 255
            outputs.append(torch.where(torch.from_numpy(restored)[..., None], reference, output))
        restored_batch = torch.stack(outputs)
        output = restored_batch.to(image.device)
        path = _history_path(extra_pnginfo, frame.prepare_id)
        if path is not None:
            _save_previous(path, frame.source, restored_batch)
        return (output,)


def _rgb8(image):
    # ComfyUI's Save Image uses this conversion before writing model results to PNG.
    return np.clip(image.numpy() * 255.0, 0, 255).astype(np.uint8)

from .nodes import AVSPixelPerfectPrepare, AVSPixelPerfectRestore

NODE_CLASS_MAPPINGS = {
    "AVSPixelPerfectPrepare": AVSPixelPerfectPrepare,
    "AVSPixelPerfectRestore": AVSPixelPerfectRestore,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AVSPixelPerfectPrepare": "AVS Pixel Perfect Prepare",
    "AVSPixelPerfectRestore": "AVS Pixel Perfect Restore",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

from io import BytesIO
from pathlib import Path
from PIL import Image, ImageOps


MAX_LOGO_DIMENSION = 512


def compress_and_save_logo(raw_bytes: bytes, destination: Path) -> Path:
    """
    Validates, auto-orients, resizes (max 512x512), and compresses an uploaded
    brand logo as an optimized PNG (preserving transparency when present).
    """
    with Image.open(BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in img.getbands() else "RGB")

        img.thumbnail((MAX_LOGO_DIMENSION, MAX_LOGO_DIMENSION), Image.Resampling.LANCZOS)

        destination.parent.mkdir(parents=True, exist_ok=True)
        img.save(destination, format="PNG", optimize=True)

    return destination

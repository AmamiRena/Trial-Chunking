"""Save extracted pictures as numbered PNGs under <folder>/assets/, and formula crops under <folder>/crops/."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

log = logging.getLogger(__name__)


@dataclass
class SavedPicture:
    asset: str  # path relative to the output folder, e.g. "assets/fig-0003.png"
    image: Path | None  # the file itself: only the path is kept, so the pixels can be freed
    digest: str = ""  # sha256 of the picture as it was in the document


class AssetWriter:
    def __init__(self, out_dir: Path, min_px: int = 0):
        self.dir = out_dir / "assets"
        self.crops = out_dir / "crops"
        self.min_px = min_px
        self.count = self.crop_count = 0

    def add_image(self, image: Image.Image, digest: str = "") -> SavedPicture | None:
        """Write the image; returns None for icons/decorations smaller than min_px. ``digest``: of the file it came from."""
        if min(image.size) < self.min_px:
            return None
        digest = digest or hashlib.sha256(repr((image.mode, image.size)).encode() + image.tobytes()).hexdigest()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.count += 1
        name = f"fig-{self.count:04d}.png"
        if image.mode not in ("RGB", "RGBA", "L", "LA"):
            image = image.convert("RGB")
        image.save(self.dir / name, optimize=True)
        return SavedPicture(f"assets/{name}", self.dir / name, digest)

    def add_crop(self, image: Image.Image) -> Path:
        """Keep a formula's crop for the repair stage; crops never reach the topics."""
        self.crops.mkdir(parents=True, exist_ok=True)
        self.crop_count += 1
        path = self.crops / f"crop-{self.crop_count:04d}.png"
        image.save(path)
        return path

    def add_file(self, path: Path) -> SavedPicture | None:
        try:
            with Image.open(path) as im:
                return self.add_image(im, hashlib.sha256(path.read_bytes()).hexdigest())
        except Exception as e:  # SVG or unreadable -> skip, but say so
            log.warning("Skipping image %s: %s", path, e)
            return None

    def reset(self) -> None:
        if self.dir.exists():
            for f in self.dir.glob("fig-*.png"):
                f.unlink()
        self.count = 0

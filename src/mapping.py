"""Turning the tile classifier into a land-use map: cut a large image into tiles, classify each one."""
import numpy as np
from PIL import Image

from .analysis import softmax
from .data import METRES_PER_PIXEL, TILE, to_model_input


def to_tile(image, size=TILE):
    """Any RGB crop -> a 64x64 tile. Downscaling with a box filter averages pixels like a coarser sensor would."""
    img = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8))
    img = img.convert("RGB")
    if img.size == (size, size):
        return np.asarray(img)
    return np.asarray(img.resize((size, size), Image.BOX if img.width > size else Image.BICUBIC))


def center_square(img: Image.Image) -> Image.Image:
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    return img.crop((left, top, left + side, top + side))


def cut_tiles(image, tile_px=TILE, stride=None):
    """Cut an (H, W, 3) image into tile_px squares every `stride` pixels. Returns (tiles (N, 64, 64, 3), rows, cols).

    Each square is resized to 64x64 so that the network sees the same 640 m per tile it was trained on, as long as
    tile_px pixels of the image cover about 640 m on the ground.
    """
    image = np.asarray(image, dtype=np.uint8)
    stride = stride or tile_px
    rows = (image.shape[0] - tile_px) // stride + 1
    cols = (image.shape[1] - tile_px) // stride + 1
    if rows < 1 or cols < 1:
        raise ValueError(f"The image ({image.shape[1]}x{image.shape[0]}) is smaller than one tile ({tile_px} px)")
    tiles = [to_tile(image[r * stride:r * stride + tile_px, c * stride:c * stride + tile_px])
             for r in range(rows) for c in range(cols)]
    return np.stack(tiles), rows, cols


def classify_tiles(model, tiles, batch_size=64):
    """Class probabilities (N, 10) for 64x64 uint8 tiles."""
    logits = [model(to_model_input(tiles[i:i + batch_size]), training=False).numpy()
              for i in range(0, len(tiles), batch_size)]
    return softmax(np.concatenate(logits))


def match_colours(image, target_mean, target_std, source_stats=None):
    """Shift and scale each colour channel so the image has the training data's mean and spread.

    Different satellite products (and screenshots) render colours differently; this removes the simplest part
    of that difference. Pass `source_stats` to use statistics measured on a larger area.
    """
    img = np.asarray(image, dtype=np.float64)
    mean, std = source_stats if source_stats is not None else (img.reshape(-1, 3).mean(0), img.reshape(-1, 3).std(0))
    out = (img - mean) / np.maximum(std, 1e-6) * np.asarray(target_std) + np.asarray(target_mean)
    return np.clip(out, 0, 255).astype(np.uint8)


def area_km2(n_cells, stride_px, metres_per_pixel=METRES_PER_PIXEL):
    """Ground area covered by n grid cells (each cell = stride x stride pixels)."""
    return n_cells * (stride_px * metres_per_pixel / 1000) ** 2

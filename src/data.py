"""EuroSAT (RGB) loading, splitting and input pipelines.

EuroSAT: 27,000 Sentinel-2 satellite tiles of 64x64 pixels (10 m per pixel, so one tile covers 640 m x 640 m),
in 10 land-use classes. P. Helber, B. Bischke, A. Dengel, D. Borth (2019). MIT licence.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from .paths import DATA_DIR

EUROSAT_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
TILE = 64                 # EuroSAT tile size in pixels
METRES_PER_PIXEL = 10     # Sentinel-2 RGB bands
IMG_SIZE = (160, 160)     # MobileNetV2 input size used in the assignment
BATCH_SIZE = 32

# Folder names in the dataset, in alphabetical order (= label index), and readable names for the app
CLASS_NAMES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
               "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
DISPLAY_NAMES = ["Annual crop", "Forest", "Herbaceous vegetation", "Highway", "Industrial",
                 "Pasture", "Permanent crop", "Residential", "River", "Sea or lake"]


def _download(url, path, attempts=5):
    """Download to a .part file and rename only when complete, resuming after dropped connections."""
    part = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {path.name} ...")
    for attempt in range(1, attempts + 1):
        done = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "ab" if done else "wb") as f:
                if done and response.status != 206:   # server ignored the range: start over
                    f.truncate(0)
                total = done + int(response.headers.get("Content-Length", 0))
                while chunk := response.read(1 << 20):
                    f.write(chunk)
            if part.stat().st_size >= total:
                part.rename(path)
                return
        except OSError as error:
            print(f"  attempt {attempt} interrupted ({error}); resuming")
    raise RuntimeError(f"Could not download {url} after {attempts} attempts")


def download_eurosat(cache_dir=DATA_DIR):
    """Downloads EuroSAT RGB once (95 MB) and caches it as one compressed array file. Returns (images, labels)."""
    cache_dir = Path(cache_dir)
    cache = cache_dir / "eurosat_rgb.npz"
    if cache.exists():
        d = np.load(cache)
        return d["images"], d["labels"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "EuroSAT_RGB.zip"
    if not zip_path.exists():
        _download(EUROSAT_URL, zip_path)
    images, labels = [], []
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(".jpg"))
        for name in names:
            folder = Path(name).parent.name
            if folder not in CLASS_NAMES:
                continue
            img = Image.open(io.BytesIO(z.read(name))).convert("RGB")
            if img.size != (TILE, TILE):
                img = img.resize((TILE, TILE), Image.BILINEAR)
            images.append(np.asarray(img))
            labels.append(CLASS_NAMES.index(folder))
    images, labels = np.stack(images).astype(np.uint8), np.array(labels, dtype=np.int32)
    np.savez_compressed(cache, images=images, labels=labels)
    print(f"Loaded {len(images):,} tiles; cached to {cache}")
    return images, labels


def fake_eurosat(n_per_class=40, seed=0):
    """A tiny learnable stand-in (each class = a colour + texture). ONLY for smoke tests, never for results."""
    rng = np.random.default_rng(seed)
    colours = rng.uniform(40, 215, size=(len(CLASS_NAMES), 3))
    y = np.repeat(np.arange(len(CLASS_NAMES)), n_per_class)
    x = colours[y][:, None, None, :] + rng.normal(0, 25, (len(y), TILE, TILE, 3))
    return np.clip(x, 0, 255).astype(np.uint8), y.astype(np.int32)


def stratified_split(labels, val_fraction=0.1, test_fraction=0.2, seed=42):
    """Index arrays (train, val, test) with every class split in the same proportions."""
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])
        n_test, n_val = round(len(idx) * test_fraction), round(len(idx) * val_fraction)
        test.append(idx[:n_test])
        val.append(idx[n_test:n_test + n_val])
        train.append(idx[n_test + n_val:])
    return tuple(np.sort(np.concatenate(part)) for part in (train, val, test))


def per_class_subset(indices, labels, n_per_class, seed=0):
    """The first n_per_class of each class after a seeded shuffle: smaller sizes are subsets of larger ones."""
    rng = np.random.default_rng(seed)
    chosen = [rng.permutation(indices[labels[indices] == c])[:n_per_class] for c in np.unique(labels[indices])]
    return np.sort(np.concatenate(chosen))


def to_model_input(tiles):
    """uint8 64x64 tiles -> float32 160x160 images in 0-255, the way image_dataset_from_directory resizes them."""
    return tf.image.resize(tf.cast(tiles, tf.float32), IMG_SIZE, method="bilinear")


def make_dataset(images, labels, batch_size=BATCH_SIZE, shuffle=False, seed=42):
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        ds = ds.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).map(lambda x, y: (to_model_input(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def channel_stats(images):
    """Per-channel mean and standard deviation (0-255), used by the app to match uploaded imagery to the data."""
    flat = images.reshape(-1, 3).astype(np.float64)
    return flat.mean(axis=0).tolist(), flat.std(axis=0).tolist()

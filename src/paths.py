"""Folder locations, relative to the repository root (so scripts work from any working directory)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
SCENES_DIR = ASSETS_DIR / "scenes"
DATA_DIR = ROOT / "data"

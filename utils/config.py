from __future__ import annotations

"""Project wide constants and paths.

This module centralises configuration such as file locations and card
metadata so the rest of the codebase can simply import from here.  Paths
are resolved relative to the repository root.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
LOG_DIR = ROOT_DIR / "logs"

# Location of the YOLOv8 weights.  The detector will automatically download
# this file if it does not already exist.
WEIGHTS_PATH = MODEL_DIR / "cr_yolov8.pt"
WEIGHTS_URL = (
    "https://github.com/wty-yy/Clash-Royale-Dataset/releases/download/v0.1/"
    "cr_yolov8.pt"
)

# Elixir regeneration rules (seconds per elixir) for the different phases
# of a match.  Only the single elixir value is used by default but the
# others are provided for completeness.
ELIXIR_REGEN_SINGLE = 2.8
ELIXIR_REGEN_DOUBLE = 1.4
ELIXIR_REGEN_TRIPLE = 0.9
MAX_ELIXIR = 10

# Known champion cards – these trigger a three card cycle while the
# champion is alive.  Detection of whether the champion is still present on
# the board is handled via a simple timeout in the tracker.
CHAMPION_CARDS = {
    "Archer Queen",
    "Skeleton King",
    "Golden Knight",
    "Monk",
    "Mighty Miner",
}

# Directory initialisation -------------------------------------------------
MODEL_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)


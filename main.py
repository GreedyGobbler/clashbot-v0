"""Entry point for the Clash Royale opponent tracker overlay.

This script wires together the detection, cycle tracking, elixir estimation
and overlay components to produce a live heads‑up display of the opponent's
hand and resources. It uses a locally saved YOLOv8 model and auto-detects
the Clash Royale game window.
"""

from __future__ import annotations

import os
import sys
import logging
from typing import Optional, Tuple

from card_detector import CardDetector
from cycle_tracker import CycleTracker
from elixir_estimator import ElixirEstimator
from overlay_ui import OverlayUI

# New imports for window detection
import pygetwindow as gw
import win32gui
import win32con


# Add dataset path for constants and model usage
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "clash_royale_dataset")))

logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s',
    stream=sys.stdout,
)
LOGGER = logging.getLogger(__name__)

# ✅ Use your local model path
weights_path = os.path.join("Clash_Royale_Dataset", "utils", "yolov8n.pt")
if not os.path.isfile(weights_path):
    raise FileNotFoundError(f"❌ Model file not found at: {weights_path}")


def get_window_region(window_title: str) -> Optional[Tuple[int, int, int, int]]:
    """Get (x, y, width, height) of a window matching the title."""
    def enum_handler(hwnd, result):
        if win32gui.IsWindowVisible(hwnd):
            window_text = win32gui.GetWindowText(hwnd)
            if window_title.lower() in window_text.lower():
                rect = win32gui.GetWindowRect(hwnd)
                result.append((hwnd, rect))

    windows = []
    win32gui.EnumWindows(enum_handler, windows)

    if not windows:
        LOGGER.error(f"No visible window found with title containing '{window_title}'")
        return None

    hwnd, (left, top, right, bottom) = windows[0]
    width = right - left
    height = bottom - top
    return (left, top, width, height)



def main(region: Optional[Tuple[int, int, int, int]] = None, overlay_pos: Optional[Tuple[int, int]] = None) -> None:
    """Run the Clash Royale opponent overlay."""
    if region is None:
        window_title = input("Enter the Clash Royale window title (e.g. 'BlueStacks'): ").strip()
        region = get_window_region(window_title)
        if region is None:
            LOGGER.error("Aborting: could not detect the game window.")
            return

    cycle_tracker = CycleTracker()
    elixir_estimator = ElixirEstimator()
    overlay = OverlayUI(position=overlay_pos)
    detector = CardDetector(weights_path, region=region)

    def on_card_detected(card_name: str) -> None:
        cycle_tracker.card_played(card_name)
        elixir_estimator.on_card_played(card_name)
        hand = cycle_tracker.get_current_hand()
        next_card = cycle_tracker.get_next_card()
        elixir = elixir_estimator.get_current_elixir()
        overlay.set_state(hand, next_card, elixir)

    LOGGER.info(f"🟩 Starting detection in region: {region}")
    detector.start(on_card_detected)
    try:
        overlay.run()
    finally:
        LOGGER.info('🟥 Stopping detector...')
        detector.stop()


if __name__ == '__main__':
    main()



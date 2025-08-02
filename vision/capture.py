from __future__ import annotations

"""Window capture utilities using ``mss`` and ``pywinctl``.

This module provides a small helper class capable of locating the Clash
Royale game window and streaming frames from the top card bar region at a
fixed frame rate.  The class yields NumPy arrays compatible with OpenCV
and the Ultralytics YOLO model.
"""

from typing import Generator
import time

import mss
import numpy as np
import pywinctl as pwc
import pytesseract
import cv2


class WindowCapture:
    """Capture frames from the Clash Royale window."""

    def __init__(self, window_title: str, fps: float = 30.0, bar_height_ratio: float = 0.2) -> None:
        windows = pwc.getWindowsWithTitle(window_title)
        if not windows:
            raise RuntimeError(f"Window '{window_title}' not found")
        self._win = windows[0]
        self._monitor = {
            "top": int(self._win.top),
            "left": int(self._win.left),
            "width": int(self._win.width),
            "height": int(self._win.height),
        }
        self._bar_height = int(self._monitor["height"] * bar_height_ratio)
        self._sct = mss.mss()
        self._frame_delay = 1.0 / fps if fps > 0 else 0.0

    # ------------------------------------------------------------------
    def frames(self) -> Generator[np.ndarray, None, None]:
        """Yield frames of the top card bar region at the target frame rate."""
        while True:
            start = time.time()
            grab = self._sct.grab(self._monitor)
            frame = np.array(grab)[:, :, :3]  # drop alpha channel
            card_bar = frame[: self._bar_height, :, :]
            yield card_bar
            elapsed = time.time() - start
            to_sleep = self._frame_delay - elapsed
            if to_sleep > 0:
                time.sleep(to_sleep)

    # ------------------------------------------------------------------
    def is_battle_frame(self, frame: np.ndarray) -> bool:
        """Rough heuristic to determine if the capture appears to be in battle."""
        # The spectator view contains the text "Spectating" at the top of the
        # screen when not in a match.  We perform a lightweight OCR check for
        # this word; if it is present we ignore the frame.  This is a best
        # effort heuristic and may produce false positives/negatives.
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            text = pytesseract.image_to_string(gray).lower()
            return "spectating" not in text and "spectator" not in text
        except Exception:
            return True

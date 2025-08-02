from __future__ import annotations

"""YOLOv8 based card detection and elixir OCR."""

from typing import Callable, Optional
import threading
import time
import urllib.request

import cv2
import numpy as np
import pytesseract
from ultralytics import YOLO

from .capture import WindowCapture
from utils.config import WEIGHTS_PATH, WEIGHTS_URL


class Detector:
    """Wraps YOLOv8 inference and elixir OCR in a background thread."""

    def __init__(self, window_title: str, callback: Callable[[str, Optional[int]], None], fps: float = 30.0) -> None:
        self._callback = callback
        self._capture = WindowCapture(window_title, fps=fps)
        self._model = YOLO(str(self._ensure_weights()))
        self._running = False
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    def _ensure_weights(self) -> str:
        if not WEIGHTS_PATH.exists():
            WEIGHTS_PATH.parent.mkdir(exist_ok=True)
            urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
        return str(WEIGHTS_PATH)

    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    # ------------------------------------------------------------------
    def _loop(self) -> None:
        for frame in self._capture.frames():
            if not self._running:
                break
            if not self._capture.is_battle_frame(frame):
                continue
            results = self._model.predict(frame, verbose=False)
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                classes = boxes.cls.cpu().numpy().astype(int)
                for cls_id in classes:
                    name = self._model.names.get(cls_id, str(cls_id))
                    delta = self._read_elixir_delta(frame)
                    self._callback(name, delta)

    # ------------------------------------------------------------------
    def _read_elixir_delta(self, frame: np.ndarray) -> Optional[int]:
        """Read the elixir delta string (e.g. ``-6``) from the frame."""
        h, w, _ = frame.shape
        roi = frame[int(h * 0.1): int(h * 0.3), int(w * 0.4): int(w * 0.6)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray, config="--psm 7 -c tessedit_char_whitelist=+-0123456789")
        text = text.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            return None

"""Real‑time opponent card detection using YOLOv8.

This module wraps the Ultralytics YOLOv8 model to detect opponent cards on
the player's screen.  It uses ``pyautogui`` to capture a region of the
screen at a target frame rate and feeds each frame into the model.  When
cards are detected above a confidence threshold, a callback is invoked
with the name of the detected card.  The detection runs on a background
thread so that the main application remains responsive.

The detector assumes that the capture region contains the opponent's side
of the arena where cards are spawned.  You may need to adjust the region
according to your monitor resolution and Clash Royale window position.  If
``region`` is ``None`` the full primary monitor will be captured.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional, Tuple

import cv2  # type: ignore
import numpy as np
import pyautogui  # type: ignore
from screeninfo import get_monitors  # type: ignore
from ultralytics import YOLO  # type: ignore


class CardDetector:
    """Detect opponent cards in real time using a YOLOv8 model."""

    def __init__(
        self,
        weights_path: str,
        region: Optional[Tuple[int, int, int, int]] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        frame_rate: float = 8.0,
    ) -> None:
        """Initialise the card detector.

        Parameters
        ----------
        weights_path: str
            Path to the YOLOv8 weights (``.pt``) file.  This file should
            reside in the ``models/`` directory of your project.  If the file
            cannot be loaded an exception will be raised.
        region: tuple(int, int, int, int), optional
            Screen region to capture as ``(left, top, width, height)``.  If
            ``None`` the entire primary monitor will be captured.
        conf_threshold: float
            Confidence threshold for filtering detections.  Only boxes with
            confidence scores above this value will trigger callbacks.
        iou_threshold: float
            IoU threshold for non‑maximum suppression.  Leave at default
            unless you are fine‑tuning detection behaviour.
        frame_rate: float
            Target number of frames to process per second.  Higher values
            increase responsiveness but also CPU usage.
        """
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.frame_delay = 1.0 / frame_rate if frame_rate > 0 else 0
        # Determine capture region.
        if region is None:
            monitors = get_monitors()
            if monitors:
                m = monitors[0]
                self.region = (m.x, m.y, m.width, m.height)
            else:
                # Fallback to primary screen size via pyautogui
                width, height = pyautogui.size()
                self.region = (0, 0, width, height)
        else:
            self.region = region
        # Internal control flag and thread reference.
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self, callback: Callable[[str], None]) -> None:
        """Start the detection loop on a background thread.

        The provided ``callback`` will be called with the name of each
        detected card whose confidence exceeds ``conf_threshold``.  If the
        detector is already running this method has no effect.

        Parameters
        ----------
        callback: Callable[[str], None]
            Function to invoke when a card is detected.  The callback should
            be thread‑safe if it touches shared state.
        """
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, args=(callback,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the detection loop."""
        self._running = False
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _run(self, callback: Callable[[str], None]) -> None:
        """Internal worker function executed on the detection thread."""
        last_frame_time = 0.0
        while self._running:
            start_time = time.time()
            # Capture screenshot of the designated region.  pyautogui returns
            # an RGB PIL image which we convert to a BGR NumPy array for
            # OpenCV/YOLO processing.
            screenshot = pyautogui.screenshot(region=self.region)
            frame = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
            # Perform inference.  We disable verbose logging for better
            # performance.  The model returns a list of results, we take
            # the first element as we only passed a single image.
            results = self.model.predict(
                source=frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )
            if results:
                r = results[0]
                boxes = r.boxes
                if boxes is not None and hasattr(boxes, 'cls'):
                    classes = boxes.cls.cpu().numpy().astype(int)
                    confidences = boxes.conf.cpu().numpy()
                    for idx, class_id in enumerate(classes):
                        conf = confidences[idx]
                        # Additional confidence check (the model API already
                        # applies conf threshold but we double‑check for safety).
                        if conf < self.conf_threshold:
                            continue
                        card_name = self.model.names.get(class_id, str(class_id))
                        callback(card_name)
            # Throttle frame rate.
            elapsed = time.time() - start_time
            sleep_time = self.frame_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

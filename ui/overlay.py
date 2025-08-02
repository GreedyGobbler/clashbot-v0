from __future__ import annotations

"""Simple OpenCV based overlay for visualising opponent state."""

from typing import List, Optional
import numpy as np
import cv2


class Overlay:
    def __init__(self, window_name: str = "CR Tracker", size=(400, 200)) -> None:
        self.window_name = window_name
        self.size = size
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, *size)
        self._hand: List[str] = ["?"] * 4
        self._next: Optional[str] = None
        self._elixir: float = 5.0

    def set_state(self, hand: List[str], next_card: Optional[str], elixir: float) -> None:
        self._hand = hand
        self._next = next_card
        self._elixir = elixir

    def render(self) -> None:
        img = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
        y = 30
        for i, card in enumerate(self._hand, 1):
            cv2.putText(img, f"{i}. {card}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y += 30
        cv2.putText(img, f"Next: {self._next or '?'}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        y += 30
        cv2.putText(img, f"Elixir: {self._elixir:.1f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        cv2.imshow(self.window_name, img)
        cv2.waitKey(1)

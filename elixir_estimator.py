"""Opponent elixir estimation.

This module implements a simple elixir estimator based on time elapsed and
the elixir costs of cards played. Elixir in Clash Royale regenerates at a
constant rate of one elixir every 2.8 seconds during the single elixir
portion of a match. Double and triple elixir periods are not modeled
explicitly; however, because the regeneration rate changes in those phases
the estimates will be conservative (i.e. the opponent may have more elixir
than shown). To keep the implementation deterministic and easy to
understand, frame timing and concurrency concerns are handled by the caller.
"""

from __future__ import annotations

import time
import threading
from typing import Optional

# ✅ Updated import path — assumes folder is renamed to clash_royale_dataset
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "clash_royale_dataset")))

from Clash_Royale_Dataset.utils.constants import ELIXIR_REGEN_INTERVAL, MAX_ELIXIR, get_elixir_cost


class ElixirEstimator:
    """Estimate the opponent's current elixir based on plays and time."""

    def __init__(self, initial_elixir: float = 5.0) -> None:
        self._elixir: float = initial_elixir
        self._last_update: float = time.time()
        self._lock = threading.Lock()

    def _regen(self) -> None:
        now = time.time()
        elapsed = now - self._last_update
        if elapsed <= 0:
            return
        gained = elapsed / ELIXIR_REGEN_INTERVAL
        self._elixir = min(MAX_ELIXIR, self._elixir + gained)
        self._last_update = now

    def on_card_played(self, card_name: str) -> None:
        with self._lock:
            self._regen()
            cost = get_elixir_cost(card_name)
            self._elixir = max(0.0, self._elixir - cost)

    def get_current_elixir(self) -> float:
        with self._lock:
            self._regen()
            return self._elixir

    def reset(self, initial_elixir: float = 5.0) -> None:
        with self._lock:
            self._elixir = initial_elixir
            self._last_update = time.time()
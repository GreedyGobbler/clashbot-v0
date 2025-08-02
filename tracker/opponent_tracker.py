from __future__ import annotations

"""Track the opponent's deck, hand cycle and elixir."""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional
import json
import time

from utils.config import (
    CHAMPION_CARDS,
    ELIXIR_REGEN_SINGLE,
    MAX_ELIXIR,
    LOG_DIR,
)


@dataclass
class OpponentTracker:
    """Maintain state for the opponent's known deck, hand and elixir."""

    deck: List[str] = field(default_factory=list)
    hand: Deque[str] = field(default_factory=lambda: deque(maxlen=4))
    played_deck: List[str] = field(default_factory=list)
    elixir: float = 5.0
    last_update: float = field(default_factory=time.time)
    champion_ends: float = 0.0
    log: List[Dict[str, object]] = field(default_factory=list)

    # ------------------------------------------------------------------
    def _regen(self) -> None:
        now = time.time()
        elapsed = now - self.last_update
        if elapsed > 0:
            self.elixir = min(MAX_ELIXIR, self.elixir + elapsed / ELIXIR_REGEN_SINGLE)
            self.last_update = now
        if self.champion_ends and now > self.champion_ends:
            self.champion_ends = 0.0

    # ------------------------------------------------------------------
    def card_played(self, card_name: str, elixir_delta: Optional[int] = None) -> None:
        """Record that a card was played and update state accordingly."""
        self._regen()
        self.played_deck.append(card_name)
        if card_name not in self.deck and len(self.deck) < 8:
            self.deck.append(card_name)
        if card_name in CHAMPION_CARDS:
            # Champions cycle with 3 cards while active. We simulate this
            # behaviour with a fixed timeout as an approximation.
            self.champion_ends = time.time() + 15.0
        self.hand.append(card_name)
        if elixir_delta is not None:
            self.elixir = max(0.0, min(MAX_ELIXIR, self.elixir + elixir_delta))
        entry = {
            "time": time.time(),
            "card": card_name,
            "hand": list(self.hand),
            "elixir": round(self.elixir, 2),
        }
        self.log.append(entry)

    # ------------------------------------------------------------------
    def get_current_hand(self) -> List[str]:
        if len(self.deck) < 8:
            # Unknown cards represented as '?'
            known = list(self.hand)
            while len(known) < 4:
                known.append("?")
            return known
        return list(self.hand)

    def get_next_card(self) -> Optional[str]:
        if len(self.deck) < 8:
            return None
        if not self.hand:
            return None
        # The next card is the oldest one in hand when not under champion
        # cycle; during champion cycle we skip one fewer card.
        cycle_size = 3 if self.champion_ends > time.time() else 4
        idx = (-cycle_size) % len(self.deck)
        return self.deck[idx]

    # ------------------------------------------------------------------
    def save_log(self, path: Optional[Path] = None) -> Path:
        if path is None:
            path = LOG_DIR / f"match_{int(time.time())}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.log, f, indent=2)
        return path

    def reset(self) -> None:
        self.deck.clear()
        self.hand.clear()
        self.played_deck.clear()
        self.elixir = 5.0
        self.last_update = time.time()
        self.champion_ends = 0.0
        self.log.clear()

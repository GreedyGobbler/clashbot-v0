"""Opponent card cycle tracking logic.

The ``CycleTracker`` class maintains a representation of the opponent's deck
and predicts their current hand and the next card to be drawn.  When a new
card is observed via the detection pipeline, the tracker learns it as part
of the opponent's deck (up to eight unique cards).  Once all eight cards
are known, the class uses a simple pointer to simulate the opponent's
draw cycle: every time a card is played, the pointer advances and the
predicted hand and next card are updated accordingly.

This logic is a simplified approximation of Clash Royale's card cycle.
It assumes that once the opponent's deck is fully known the order of
cards in the deck corresponds to the order in which they were first seen
being played.  In reality the initial ordering may differ, but without
access to the opponent's draw pile there is no way to recover the true
ordering.  The cycle prediction is still useful for understanding what
cards may be coming up next during a match.
"""

from __future__ import annotations

import threading
from typing import List, Optional


class CycleTracker:
    """Track the opponent's deck and predict their current hand and next card.

    The tracker is thread‑safe and can be updated from a detection callback
    running in a different thread.  Methods that mutate internal state
    acquire a lock to avoid race conditions.
    """

    def __init__(self) -> None:
        # A list of up to 8 unique card names representing the opponent's deck.
        self._deck: List[str] = []
        # Pointer into the deck indicating the index of the next card to be
        # drawn into the opponent's hand.  Valid only when the deck has 8 cards.
        self._pointer: int = 0
        # Lock for thread safety.
        self._lock = threading.Lock()

    def card_played(self, card_name: str) -> None:
        """Record that the opponent has played a card.

        If the deck is not yet complete (contains fewer than eight unique
        cards) the card is appended to the deck if it hasn't been seen
        before.  Once the deck is complete, the draw pointer is advanced
        by one position.  The tracker does not attempt to validate that
        ``card_name`` matches the predicted card; in a live match cards may
        be played in any order and the model may occasionally misclassify
        them.  The goal is to maintain the cadence of the cycle rather
        than enforce strict correctness.

        Parameters
        ----------
        card_name: str
            The name of the card detected as being played.
        """
        with self._lock:
            # Learn new cards until the deck reaches 8 unique cards.
            if card_name not in self._deck and len(self._deck) < 8:
                self._deck.append(card_name)
            # Once the deck is full, move the pointer to simulate drawing the
            # next card after a play.  The modulo ensures the pointer wraps
            # around after reaching the end of the deck.
            if len(self._deck) == 8:
                self._pointer = (self._pointer + 1) % 8

    def reset(self) -> None:
        """Reset the tracker to its initial state.

        Clears the deck, resets the draw pointer and can be used when
        starting a new match.  Use this if you detect that a new match has
        begun (for example via the game clock or crown count), otherwise
        the tracker will continue with the previous state.
        """
        with self._lock:
            self._deck.clear()
            self._pointer = 0

    def get_current_hand(self) -> List[str]:
        """Return the four cards that comprise the opponent's current hand.

        If the deck is not yet complete the hand is represented by a list
        of four '?' characters.  Once the deck is complete, the hand is
        derived from the deck starting at the pointer.  Indices wrap
        around the end of the deck using modulo arithmetic.

        Returns
        -------
        List[str]
            The names of the four cards currently in the opponent's hand, or
            '?' placeholders if the deck is incomplete.
        """
        with self._lock:
            if len(self._deck) < 8:
                return ['?'] * 4
            return [self._deck[(self._pointer + i) % 8] for i in range(4)]

    def get_next_card(self) -> str:
        """Return the next card the opponent will draw.

        If the deck is not complete a '?' placeholder is returned.

        Returns
        -------
        str
            The predicted name of the next card, or '?' if unknown.
        """
        with self._lock:
            if len(self._deck) < 8:
                return '?'
            return self._deck[(self._pointer + 4) % 8]

    def get_deck(self) -> List[str]:
        """Return a copy of the current deck.

        The returned list is a snapshot and modifications to it will not
        affect the internal state of the tracker.
        """
        with self._lock:
            return list(self._deck)

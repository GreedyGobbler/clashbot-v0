"""Graphical overlay for displaying opponent information.

This module provides a simple on‑screen overlay using Tkinter.  The overlay
is borderless, always on top and semi‑transparent.  It displays the
opponent's current hand (four cards), the predicted next card and the
estimated elixir count.  Unknown cards are represented as question
marks.  The overlay reads state from the main application via
``set_state`` and updates its labels periodically.

You may customise the position, size and colours of the overlay by
modifying the constants defined at the top of the class.  If you need
images of cards or a more sophisticated UI, consider extending this
implementation or using a dedicated GUI framework such as PyQt.
"""

from __future__ import annotations

import threading
import tkinter as tk
from typing import List, Optional


class OverlayUI:
    """A lightweight overlay window for displaying opponent info."""

    # Overlay appearance constants
    BACKGROUND = '#000000'
    FOREGROUND = '#FFFFFF'
    ALPHA = 0.7  # 0 = fully transparent, 1 = opaque
    FONT = ('Helvetica', 16)
    TITLE_FONT = ('Helvetica', 18, 'bold')
    PADDING = 8

    def __init__(self, position: Optional[tuple[int, int]] = None) -> None:
        """Initialise the overlay window.

        Parameters
        ----------
        position: tuple(int, int), optional
            The (x, y) screen coordinates for the top‑left corner of the
            overlay.  If omitted the overlay will appear in the top‑right
            corner of the primary monitor.
        """
        self.root = tk.Tk()
        # Remove window decorations and keep on top
        self.root.overrideredirect(True)
        self.root.attributes('-topmost', True)
        # Semi‑transparent window
        self.root.attributes('-alpha', self.ALPHA)
        self.root.configure(background=self.BACKGROUND)
        # Determine position
        if position is None:
            # Place overlay in the top right corner by default
            screen_width = self.root.winfo_screenwidth()
            x = screen_width - 300  # 300px wide overlay
            y = 50
        else:
            x, y = position
        self.root.geometry(f"300x140+{x}+{y}")
        # State variables protected by a lock
        self._state_lock = threading.Lock()
        self._current_hand: List[str] = ['?'] * 4
        self._next_card: str = '?'
        self._elixir: float = 5.0
        # Build UI elements
        self._build_widgets()
        # Schedule periodic refresh
        self._refresh()

    def _build_widgets(self) -> None:
        """Create and layout the widgets."""
        # Title label
        title = tk.Label(
            self.root,
            text='Opponent Info',
            font=self.TITLE_FONT,
            bg=self.BACKGROUND,
            fg=self.FOREGROUND,
        )
        title.pack(padx=self.PADDING, pady=(self.PADDING, 0), anchor='w')
        # Hand label
        self.hand_label = tk.Label(
            self.root,
            text='Hand: ?',
            font=self.FONT,
            bg=self.BACKGROUND,
            fg=self.FOREGROUND,
        )
        self.hand_label.pack(padx=self.PADDING, anchor='w')
        # Next card label
        self.next_label = tk.Label(
            self.root,
            text='Next: ?',
            font=self.FONT,
            bg=self.BACKGROUND,
            fg=self.FOREGROUND,
        )
        self.next_label.pack(padx=self.PADDING, anchor='w')
        # Elixir label
        self.elixir_label = tk.Label(
            self.root,
            text='Elixir: 0',
            font=self.FONT,
            bg=self.BACKGROUND,
            fg=self.FOREGROUND,
        )
        self.elixir_label.pack(padx=self.PADDING, anchor='w')

    def set_state(self, hand: List[str], next_card: str, elixir: float) -> None:
        """Update the overlay state.

        This method can be called from any thread.  The state will be
        reflected on screen during the next scheduled refresh.

        Parameters
        ----------
        hand: List[str]
            The current four cards in the opponent's hand.
        next_card: str
            The next card the opponent will draw.
        elixir: float
            The estimated elixir count.
        """
        with self._state_lock:
            self._current_hand = hand
            self._next_card = next_card
            self._elixir = elixir

    def _refresh(self) -> None:
        """Refresh the UI labels from the internal state."""
        with self._state_lock:
            hand_text = ', '.join(self._current_hand)
            next_text = self._next_card
            elixir_text = f"{self._elixir:.1f}"
        self.hand_label.config(text=f"Hand: {hand_text}")
        self.next_label.config(text=f"Next: {next_text}")
        self.elixir_label.config(text=f"Elixir: {elixir_text}")
        # Schedule next refresh after 200 ms (~5 FPS).  Lower intervals
        # result in smoother updates but increase CPU usage.
        self.root.after(200, self._refresh)

    def run(self) -> None:
        """Enter the Tkinter main loop.  Blocks until the window is closed."""
        self.root.mainloop()

    def close(self) -> None:
        """Destroy the overlay window."""
        self.root.destroy()

from __future__ import annotations

"""Entry point for the Clash Royale spectator bot."""

import argparse
import cv2

from tracker.opponent_tracker import OpponentTracker
from vision.detector import Detector
from ui.overlay import Overlay


def main() -> None:
    parser = argparse.ArgumentParser(description="Clash Royale opponent tracker")
    parser.add_argument("--window", default="BlueStacks", help="Title of the Clash Royale window")
    args = parser.parse_args()

    tracker = OpponentTracker()
    overlay = Overlay()

    def on_detect(card: str, delta: int | None) -> None:
        tracker.card_played(card, delta)
        overlay.set_state(tracker.get_current_hand(), tracker.get_next_card(), tracker.elixir)

    detector = Detector(args.window, on_detect)
    detector.start()

    try:
        while True:
            overlay.render()
    except KeyboardInterrupt:
        pass
    finally:
        detector.stop()
        tracker.save_log()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

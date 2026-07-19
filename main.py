"""
main.py

GestureOS entry point. Loads config, starts the live dashboard (optional),
and runs the real-time gesture recognition + automation loop.

Usage:
    python main.py
    python main.py --no-window      # run headless, dashboard only
"""

import argparse
import json

from inference.recognizer import GestureRecognizer


def load_config(path="config/config.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Run GestureOS.")
    parser.add_argument("--no-window", action="store_true",
                         help="Run without the OpenCV preview window (dashboard only)")
    args = parser.parse_args()

    config = load_config()
    recognizer = GestureRecognizer(config)

    on_status_update = None
    if config["dashboard"]["enabled"]:
        from dashboard.dashboard import run_dashboard, update_status
        run_dashboard(config["dashboard"]["host"], config["dashboard"]["port"])
        on_status_update = update_status

    print("[GestureOS] Starting recognition loop. Press 'q' in the preview window to quit.")
    recognizer.run(show_window=not args.no_window, on_status_update=on_status_update)


if __name__ == "__main__":
    main()

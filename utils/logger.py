"""
utils/logger.py

Lightweight append-only logger for gesture history and system events,
used by both the inference loop and the dashboard.
"""

import os
import json
import time


class GestureLogger:
    def __init__(self, log_dir="logs", history_file="gesture_history.jsonl"):
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, history_file)

    def log_event(self, gesture, action, confidence, extra=None):
        record = {
            "timestamp": time.time(),
            "gesture": gesture,
            "action": action,
            "confidence": round(float(confidence), 4),
        }
        if extra:
            record.update(extra)

        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def tail(self, n=20):
        """Returns the last n logged events, most recent last."""
        if not os.path.exists(self.path):
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            lines = f.readlines()[-n:]
        return [json.loads(line) for line in lines]

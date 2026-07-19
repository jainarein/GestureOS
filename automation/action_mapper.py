"""
automation/action_mapper.py

Reads config/gesture_map.json and dispatches a recognized gesture to the
correct function in automation/actions.py. Also supports macros (a single
gesture triggering a sequence of actions) and simple voice+gesture gating.
"""

import json
import time

from automation import actions


class ActionMapper:
    def __init__(self, gesture_map_path="config/gesture_map.json", cooldown_seconds=0.8):
        with open(gesture_map_path, "r", encoding="utf-8") as f:
            self.gesture_map = json.load(f)
        self.cooldown_seconds = cooldown_seconds
        self._last_fired = {}

        # Named steps used by macros (see gesture_map.json -> "rock_sign")
        self._macro_steps = {
            "launch_chrome": lambda: actions.launch_app("chrome"),
            "launch_vscode": lambda: actions.launch_app("vscode"),
            "launch_terminal": lambda: actions.launch_app("terminal"),
            "launch_spotify": lambda: actions.launch_app("spotify"),
        }

        # Direct action -> function dispatch table
        self._dispatch = {
            "launch_app": lambda cfg: actions.launch_app(cfg["target"]),
            "play_pause": lambda cfg: actions.play_pause(),
            "volume_up": lambda cfg: actions.volume_up(),
            "volume_down": lambda cfg: actions.volume_down(),
            "mute": lambda cfg: actions.mute(),
            "lock_computer": lambda cfg: actions.lock_computer(),
            "screenshot": lambda cfg: actions.screenshot(),
            "sleep_mode": lambda cfg: actions.sleep_mode(),
            "left_click": lambda cfg: actions.left_click(),
            "right_click": lambda cfg: actions.right_click(),
            "double_click": lambda cfg: actions.double_click(),
            "scroll": lambda cfg: actions.scroll(20),
            "move_cursor": lambda cfg: actions.move_cursor(0, 0),  # driven by tracked position in inference loop
            "back": lambda cfg: actions.browser_back(),
            "forward": lambda cfg: actions.browser_forward(),
            "run_macro": self._run_macro,
        }

    def _run_macro(self, cfg):
        for step_name in cfg.get("steps", []):
            step_fn = self._macro_steps.get(step_name)
            if step_fn:
                step_fn()
                time.sleep(0.3)  # small stagger so apps don't fight for focus

    def _on_cooldown(self, gesture_name):
        last = self._last_fired.get(gesture_name, 0)
        return (time.time() - last) < self.cooldown_seconds

    def dispatch(self, gesture_name, voice_confirmed=True):
        """
        Executes the action mapped to `gesture_name`, respecting the cooldown
        window and (optionally) voice confirmation gating.
        Returns the action description that ran, or None if nothing fired.
        """
        if gesture_name not in self.gesture_map:
            return None
        if self._on_cooldown(gesture_name):
            return None
        if not voice_confirmed:
            return None

        cfg = self.gesture_map[gesture_name]
        action_name = cfg.get("action")
        handler = self._dispatch.get(action_name)

        if handler is None:
            print(f"[action_mapper] No handler registered for action '{action_name}'")
            return None

        handler(cfg)
        self._last_fired[gesture_name] = time.time()
        return cfg.get("description", action_name)

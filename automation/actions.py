"""
automation/actions.py

Low-level, cross-platform implementations of the actions GestureOS can
perform. Each function is deliberately small and self-contained so the
action_mapper can call them by name.

Uses pyautogui for input simulation and subprocess for app launching, so
the same action set works (with small path differences) on Windows,
macOS, and Linux.
"""

import platform
import subprocess

import pyautogui

pyautogui.FAILSAFE = True

SYSTEM = platform.system()  # 'Windows', 'Darwin', or 'Linux'

# Common desktop app launch commands, per OS. Adjust paths for your machine.
APP_COMMANDS = {
    "Windows": {
        "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "vscode": r"C:\Users\%USERNAME%\AppData\Local\Programs\Microsoft VS Code\Code.exe",
        "spotify": r"C:\Users\%USERNAME%\AppData\Roaming\Spotify\Spotify.exe",
        "terminal": "wt.exe",
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
        "explorer": "explorer.exe",
    },
    "Darwin": {
        "chrome": "open -a 'Google Chrome'",
        "vscode": "open -a 'Visual Studio Code'",
        "spotify": "open -a 'Spotify'",
        "terminal": "open -a 'Terminal'",
        "notepad": "open -a 'TextEdit'",
        "calculator": "open -a 'Calculator'",
        "explorer": "open .",
    },
    "Linux": {
        "chrome": "google-chrome",
        "vscode": "code",
        "spotify": "spotify",
        "terminal": "x-terminal-emulator",
        "notepad": "gedit",
        "calculator": "gnome-calculator",
        "explorer": "nautilus",
    },
}


# ---------------------------------------------------------------- App launcher
def launch_app(app_key):
    cmd = APP_COMMANDS.get(SYSTEM, {}).get(app_key)
    if not cmd:
        print(f"[actions] No launch command configured for '{app_key}' on {SYSTEM}")
        return
    try:
        subprocess.Popen(cmd, shell=True)
        print(f"[actions] Launched {app_key}")
    except Exception as exc:
        print(f"[actions] Failed to launch {app_key}: {exc}")


# --------------------------------------------------------------------- Media
def play_pause():
    pyautogui.press("playpause")

def next_track():
    pyautogui.press("nexttrack")

def previous_track():
    pyautogui.press("prevtrack")

def volume_up():
    pyautogui.press("volumeup")

def volume_down():
    pyautogui.press("volumedown")

def mute():
    pyautogui.press("volumemute")


# -------------------------------------------------------------------- System
def lock_computer():
    if SYSTEM == "Windows":
        subprocess.run("rundll32.exe user32.dll,LockWorkStation", shell=True)
    elif SYSTEM == "Darwin":
        subprocess.run(
            "pmset displaysleepnow", shell=True
        )
    else:
        subprocess.run("xdg-screensaver lock", shell=True)

def screenshot(path="logs/screenshot.png"):
    img = pyautogui.screenshot()
    img.save(path)
    print(f"[actions] Screenshot saved to {path}")

def sleep_mode():
    if SYSTEM == "Windows":
        subprocess.run("rundll32.exe powrprof.dll,SetSuspendState 0,1,0", shell=True)
    elif SYSTEM == "Darwin":
        subprocess.run("pmset sleepnow", shell=True)
    else:
        subprocess.run("systemctl suspend", shell=True)


# --------------------------------------------------------------------- Mouse
def move_cursor(dx, dy):
    pyautogui.moveRel(dx, dy, duration=0.05)

def left_click():
    pyautogui.click(button="left")

def right_click():
    pyautogui.click(button="right")

def double_click():
    pyautogui.doubleClick()

def drag_to(x, y):
    pyautogui.dragTo(x, y, duration=0.2)

def scroll(amount):
    pyautogui.scroll(amount)


# ------------------------------------------------------------------- Browser
def browser_back():
    pyautogui.hotkey("alt", "left") if SYSTEM != "Darwin" else pyautogui.hotkey("command", "left")

def browser_forward():
    pyautogui.hotkey("alt", "right") if SYSTEM != "Darwin" else pyautogui.hotkey("command", "right")

def new_tab():
    mod = "command" if SYSTEM == "Darwin" else "ctrl"
    pyautogui.hotkey(mod, "t")

def close_tab():
    mod = "command" if SYSTEM == "Darwin" else "ctrl"
    pyautogui.hotkey(mod, "w")


# -------------------------------------------------------------- Presentation
def next_slide():
    pyautogui.press("right")

def previous_slide():
    pyautogui.press("left")

def start_presentation():
    pyautogui.press("f5")

def end_presentation():
    pyautogui.press("esc")

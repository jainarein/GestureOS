# GestureOS

AI-powered, gesture-controlled desktop assistant. Control your computer —
launch apps, manage media, automate workflows — using hand gestures
detected in real time through a webcam, with no keyboard or mouse.

## How it works

```
Webcam frame -> Hand detection -> 21 landmarks -> Normalize
             -> Neural network prediction -> Confidence gate (>=85%)
             -> Action mapper -> OS command executed
```

- **Detection**: MediaPipe Hands tracks 21 landmarks per hand.
- **Classification**: a small dense neural network (128 -> 64 -> softmax)
  classifies the normalized landmark vector into one of the trained
  gesture classes.
- **Automation**: a JSON-driven action mapper (`config/gesture_map.json`)
  translates a recognized gesture into an OS-level action — app launch,
  media control, mouse/keyboard input, or a multi-step macro.
- **Dashboard**: a local live web dashboard shows the current gesture,
  confidence, FPS, and recent action history while the system runs.

## Project structure

```
GestureOS/
├── main.py                    # entry point — wires everything together
├── config/
│   ├── config.json            # camera, model, dashboard settings
│   └── gesture_map.json       # gesture -> action mappings (user-editable)
├── utils/
│   ├── landmarks.py           # MediaPipe extraction + normalization
│   └── logger.py              # gesture history logging
├── models/
│   └── gesture_classifier.py  # neural network architecture
├── training/
│   ├── collect_data.py        # record labeled gesture samples
│   └── train.py                # train the classifier on collected data
├── inference/
│   └── recognizer.py          # real-time detection -> prediction -> dispatch loop
├── automation/
│   ├── actions.py             # low-level OS actions (cross-platform)
│   └── action_mapper.py       # gesture -> action dispatch + macros
├── dashboard/
│   └── dashboard.py           # Flask live status dashboard
├── dataset/                   # recorded training samples (CSV per gesture)
└── logs/                      # gesture history log
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Collect training data

Record samples for each gesture you want recognized:

```bash
python training/collect_data.py --gesture peace_sign --samples 500
python training/collect_data.py --gesture thumbs_up --samples 500
# ... repeat for each gesture in config/gesture_map.json
```

Press `c` to capture a sample, `q` to stop early. Alternatively, point
`training/train.py` at a converted public dataset (HaGRID, LeapGestRecog)
placed in `dataset/` in the same CSV format.

## 2. Train the model

```bash
python training/train.py
```

Saves `models/gesture_classifier.h5` and `models/labels.json`.

## 3. Run GestureOS

```bash
python main.py
```

- A preview window shows the camera feed with hand landmarks overlaid.
- Open **http://127.0.0.1:8765** for the live dashboard.
- Press `q` in the preview window to stop.

## Customizing gestures and actions

Edit `config/gesture_map.json` — no code changes needed to remap a
gesture to a different action, add a macro, or point an app launch at a
different executable path (see `automation/actions.py` `APP_COMMANDS`
for per-OS paths).

## Notes

- Tested against Windows, macOS, and Linux action paths — adjust
  `APP_COMMANDS` in `automation/actions.py` for your local install paths.
- The dense classifier suits static poses (fist, palm, OK sign). For
  motion gestures (swipe, circle), swap in the LSTM variant in
  `models/gesture_classifier.py` (`build_sequence_model`) and adapt the
  data collection script to record short landmark sequences instead of
  single frames.

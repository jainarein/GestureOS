"""
inference/recognizer.py

Real-time recognition loop:
  camera frame -> hand landmarks -> normalized features -> model prediction
  -> confidence gate -> action dispatch -> dashboard/log update

This is the "engine" referenced in main.py.
"""

import time

import cv2
import numpy as np

from utils.landmarks import HandLandmarkExtractor, normalize_landmarks
from utils.logger import GestureLogger
from models.gesture_classifier import load_model, load_labels
from automation.action_mapper import ActionMapper


class GestureRecognizer:
    def __init__(self, config):
        cam_cfg = config["camera"]
        rec_cfg = config["recognition"]

        self.extractor = HandLandmarkExtractor(
            max_num_hands=cam_cfg["max_num_hands"],
            min_detection_confidence=cam_cfg["min_detection_confidence"],
            min_tracking_confidence=cam_cfg["min_tracking_confidence"],
        )

        self.model = load_model(rec_cfg["model_path"])
        self.labels = load_labels(rec_cfg["labels_path"])
        self.confidence_threshold = rec_cfg["confidence_threshold"]

        self.action_mapper = ActionMapper(cooldown_seconds=rec_cfg["cooldown_seconds"])
        self.logger = GestureLogger(log_dir=config["logging"]["log_dir"])

        self.cam_cfg = cam_cfg
        self.latest_status = {
            "gesture": None,
            "confidence": 0.0,
            "action": None,
            "fps": 0.0,
        }

    def _predict(self, feature_vector):
        probs = self.model.predict(feature_vector[np.newaxis, :], verbose=0)[0]
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])
        return self.labels[class_idx], confidence

    def run(self, show_window=True, on_status_update=None):
        """
        Runs the recognition loop until 'q' is pressed (or the process is
        stopped externally). `on_status_update`, if provided, is called with
        the latest status dict every frame -- this is how the dashboard
        stays in sync.
        """
        cap = cv2.VideoCapture(self.cam_cfg["device_index"])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cam_cfg["frame_width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cam_cfg["frame_height"])

        prev_time = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = self.extractor.process(rgb)

                gesture_name, confidence, action_desc = None, 0.0, None

                if result.multi_hand_landmarks:
                    hand_landmarks = result.multi_hand_landmarks[0]
                    raw = self.extractor.get_landmark_list(hand_landmarks)
                    features = normalize_landmarks(raw)

                    gesture_name, confidence = self._predict(features)

                    if confidence >= self.confidence_threshold:
                        action_desc = self.action_mapper.dispatch(gesture_name)
                        if action_desc:
                            self.logger.log_event(gesture_name, action_desc, confidence)

                    if show_window:
                        self.extractor.drawing_utils.draw_landmarks(
                            frame, hand_landmarks, self.extractor._mp_hands.HAND_CONNECTIONS
                        )

                now = time.time()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now

                self.latest_status.update({
                    "gesture": gesture_name,
                    "confidence": round(confidence, 3),
                    "action": action_desc,
                    "fps": round(fps, 1),
                })

                if on_status_update:
                    on_status_update(self.latest_status)

                if show_window:
                    label = f"{gesture_name or '-'} ({confidence:.0%})  FPS: {fps:.0f}"
                    cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (0, 255, 0), 2)
                    cv2.imshow("GestureOS", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        finally:
            cap.release()
            if show_window:
                cv2.destroyAllWindows()
            self.extractor.close()

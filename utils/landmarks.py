"""
utils/landmarks.py

Hand landmark extraction (via MediaPipe) and normalization utilities.
These functions turn a raw camera frame into a fixed-length, scale- and
position-independent feature vector that the classifier can consume.
"""

import numpy as np

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - allows the module to be imported
    mp = None         # for unit tests / environments without mediapipe installed


NUM_LANDMARKS = 21
FEATURE_LENGTH = NUM_LANDMARKS * 3  # x, y, z per landmark


class HandLandmarkExtractor:
    """Wraps MediaPipe Hands to extract raw landmark coordinates from a frame."""

    def __init__(self, max_num_hands=1, min_detection_confidence=0.7,
                 min_tracking_confidence=0.6):
        if mp is None:
            raise ImportError(
                "mediapipe is not installed. Run: pip install mediapipe"
            )
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.drawing_utils = mp.solutions.drawing_utils
        self.drawing_styles = mp.solutions.drawing_styles

    def process(self, rgb_frame):
        """Runs detection on an RGB frame. Returns the raw MediaPipe result."""
        return self._hands.process(rgb_frame)

    def get_landmark_list(self, hand_landmarks):
        """Flattens a MediaPipe hand_landmarks object into a list of 63 floats."""
        coords = []
        for lm in hand_landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])
        return coords

    def close(self):
        self._hands.close()


def normalize_landmarks(landmark_list):
    """
    Normalizes a flat list of 63 landmark values (21 points x,y,z) so that:
      - the wrist (landmark 0) becomes the origin
      - the whole hand is scaled to fit within [-1, 1]

    This makes the feature vector invariant to the hand's distance from the
    camera and its position within the frame.
    """
    arr = np.array(landmark_list, dtype=np.float32).reshape(NUM_LANDMARKS, 3)
    wrist = arr[0].copy()
    arr -= wrist

    max_val = np.max(np.abs(arr))
    if max_val > 1e-6:
        arr /= max_val

    return arr.flatten()


def landmarks_to_feature_vector(hand_landmarks, extractor: HandLandmarkExtractor):
    """Convenience wrapper: MediaPipe hand_landmarks -> normalized feature vector."""
    raw = extractor.get_landmark_list(hand_landmarks)
    return normalize_landmarks(raw)

"""
training/collect_data.py

Records labeled hand-landmark samples from the webcam to build a training
dataset. Run once per gesture you want the model to learn.

Usage:
    python training/collect_data.py --gesture peace_sign --samples 500

Each sample is a normalized 63-value feature vector, appended as a row to
dataset/<gesture>.csv.
"""

import argparse
import csv
import os
import sys

import cv2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.landmarks import HandLandmarkExtractor, normalize_landmarks  # noqa: E402


def collect(gesture_name, num_samples, dataset_dir="dataset", camera_index=0):
    os.makedirs(dataset_dir, exist_ok=True)
    out_path = os.path.join(dataset_dir, f"{gesture_name}.csv")

    extractor = HandLandmarkExtractor(max_num_hands=1)
    cap = cv2.VideoCapture(camera_index)

    collected = 0
    print(f"[GestureOS] Collecting {num_samples} samples for '{gesture_name}'.")
    print("Press 'c' to capture a sample, 'q' to quit early.")

    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        while collected < num_samples:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = extractor.process(rgb)

            display = frame.copy()
            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    extractor.drawing_utils.draw_landmarks(
                        display, hand_landmarks, extractor._mp_hands.HAND_CONNECTIONS
                    )

            cv2.putText(display, f"{gesture_name}: {collected}/{num_samples}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("GestureOS - Data Collection", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c") and result.multi_hand_landmarks:
                raw = extractor.get_landmark_list(result.multi_hand_landmarks[0])
                normalized = normalize_landmarks(raw)
                writer.writerow(normalized.tolist())
                collected += 1

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()
    print(f"[GestureOS] Saved {collected} samples to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect gesture training data.")
    parser.add_argument("--gesture", required=True, help="Gesture label, e.g. peace_sign")
    parser.add_argument("--samples", type=int, default=500, help="Number of samples to record")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    args = parser.parse_args()

    collect(args.gesture, args.samples, camera_index=args.camera)

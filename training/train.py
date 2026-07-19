"""
training/train.py

Loads all dataset/<gesture>.csv files, trains the dense gesture classifier,
and saves the trained model + label map to models/.

Usage:
    python training/train.py
"""

import glob
import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gesture_classifier import build_model, save_labels  # noqa: E402


def load_dataset(dataset_dir="dataset"):
    csv_files = sorted(glob.glob(os.path.join(dataset_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {dataset_dir}. "
            "Run training/collect_data.py first, or use a public dataset "
            "(HaGRID, LeapGestRecog) converted to this format."
        )

    X, y, labels = [], [], []
    for idx, path in enumerate(csv_files):
        gesture_name = os.path.splitext(os.path.basename(path))[0]
        labels.append(gesture_name)
        data = np.loadtxt(path, delimiter=",")
        if data.ndim == 1:
            data = data.reshape(1, -1)
        X.append(data)
        y.append(np.full(len(data), idx))

    X = np.vstack(X)
    y = np.concatenate(y)
    return X, y, labels


def main():
    print("[GestureOS] Loading dataset...")
    X, y, labels = load_dataset()
    print(f"[GestureOS] {len(X)} samples across {len(labels)} gesture classes: {labels}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model(num_classes=len(labels))
    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        verbose=2,
    )

    os.makedirs("models", exist_ok=True)
    model.save("models/gesture_classifier.h5")
    save_labels(labels, "models/labels.json")

    val_acc = history.history["val_accuracy"][-1]
    print(f"[GestureOS] Training complete. Final validation accuracy: {val_acc:.2%}")
    print("[GestureOS] Model saved to models/gesture_classifier.h5")
    print("[GestureOS] Labels saved to models/labels.json")


if __name__ == "__main__":
    main()

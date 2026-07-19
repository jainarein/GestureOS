"""
models/gesture_classifier.py

Defines the gesture classification neural network described in the project
spec: Dense -> ReLU -> Dropout -> Dense -> ReLU -> Dropout -> Dense -> Softmax.

Input:  63 features (21 hand landmarks x, y, z), normalized.
Output: probability distribution over gesture classes.
"""

import json
import os

import tensorflow as tf
from tensorflow.keras import layers, models

from utils.landmarks import FEATURE_LENGTH


def build_model(num_classes, input_dim=FEATURE_LENGTH):
    """Builds and compiles the dense gesture classifier."""
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_sequence_model(num_classes, sequence_length=30, input_dim=FEATURE_LENGTH):
    """
    Optional LSTM variant for gestures that depend on motion over time
    (e.g. swipe left/right, circle motion), rather than a single static pose.
    """
    model = models.Sequential([
        layers.Input(shape=(sequence_length, input_dim)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(32),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_labels(labels, path="models/labels.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)


def load_labels(path="models/labels.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model(path="models/gesture_classifier.h5"):
    return tf.keras.models.load_model(path)

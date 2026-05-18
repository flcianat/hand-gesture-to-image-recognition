#!/usr/bin/env python
# -*- coding: utf-8 -*-

import csv
import copy
import argparse
import itertools
import os
from collections import deque
from pathlib import Path

import cv2 as cv
import mediapipe as mp

from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

from utils import CvFpsCalc


# ================= SAFE MODEL LOADING =================
try:
    from model import KeyPointClassifier
    keypoint_classifier = KeyPointClassifier()
    MODEL_OK = True
except Exception as e:
    print("[WARNING] KeyPointClassifier not loaded:", e)
    keypoint_classifier = None
    MODEL_OK = False

try:
    from model import PointHistoryClassifier
    point_history_classifier = PointHistoryClassifier()
except Exception as e:
    print("[WARNING] PointHistoryClassifier not loaded:", e)
    point_history_classifier = None


# ================= ARGUMENTS =================
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--min_detection_confidence", type=float, default=0.7)
    parser.add_argument("--min_tracking_confidence", type=float, default=0.5)
    return parser.parse_args()


# ================= MAIN =================
def main():
    args = get_args()

    print("\n[INFO] App started")
    print("[INFO] MODEL OK:", MODEL_OK)
    print("[DEBUG] Current working dir:", os.getcwd())

    keypoint_csv_path = Path("model/keypoint_classifier/keypoint.csv")
    keypoint_csv_path.parent.mkdir(parents=True, exist_ok=True)
    keypoint_csv_path.touch(exist_ok=True)

    print("[DEBUG] Keypoint CSV path:", keypoint_csv_path.resolve())

    keypoint_classifier_labels = load_labels(
        "model/keypoint_classifier/keypoint_classifier_label.csv"
    )

    print("[DEBUG] Loaded labels:", keypoint_classifier_labels)

    print(f"[DEBUG] Opening camera device {args.device}...")

    cap = cv.VideoCapture(args.device, cv.CAP_DSHOW)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera device {args.device}")
        return

    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

    print("[DEBUG] Camera opened successfully")

    base_options = BaseOptions(model_asset_path="hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )

    hands = vision.HandLandmarker.create_from_options(options)

    cvFpsCalc = CvFpsCalc(buffer_len=10)

    history_length = 16
    point_history = deque(maxlen=history_length)

    mode = 0
    number = -1
    selected_number = -1

    while True:
        fps = cvFpsCalc.get()

        key = cv.waitKey(10)

        if key != -1:
            print(f"[DEBUG] Key pressed: {key}")

        if key == 27:
            print("[INFO] ESC pressed. Exiting.")
            break

        new_number, mode = select_mode(key, mode)

        if new_number != -1:
            selected_number = new_number

        number = selected_number

        ret, image = cap.read()

        if not ret:
            print("[ERROR] Failed to read from camera.")
            break

        debug_image = copy.deepcopy(image)

        rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        results = hands.detect(mp_image)

        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                pre_landmarks = pre_process_landmark(landmark_list)

                if len(landmark_list) > 8:
                    point_history.append(landmark_list[8])
                else:
                    point_history.append([0, 0])

                if mode == 1:
                    if number != -1:
                        print(f"[DEBUG] Hand detected while saving label #{number}")
                    else:
                        print("[DEBUG] Hand detected in keypoint logging mode, but no label number pressed.")

                    logging_csv(
                        number=number,
                        mode=mode,
                        landmark_list=pre_landmarks,
                        point_history_list=list(point_history),
                    )

                if MODEL_OK:
                    hand_sign_id = keypoint_classifier(pre_landmarks)
                else:
                    hand_sign_id = -1

                if MODEL_OK and 0 <= hand_sign_id < len(keypoint_classifier_labels):
                    label = clean_label(keypoint_classifier_labels[hand_sign_id])
                else:
                    label = "NO MODEL"

                debug_image = draw_landmarks(debug_image, landmark_list)

                cv.putText(
                    debug_image,
                    label,
                    (50, 50),
                    cv.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                if label != "NO MODEL":
                    debug_image = overlay_gesture_image(debug_image, label)

        else:
            point_history.append([0, 0])

            if mode == 1:
                cv.putText(
                    debug_image,
                    "No hand detected",
                    (50, 50),
                    cv.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )

        debug_image = draw_info(debug_image, fps, mode, number)

        cv.imshow("Hand Gesture Recognition", debug_image)

    cap.release()
    cv.destroyAllWindows()


# ================= HELPERS =================

def select_mode(key, mode):
    number = -1

    if 48 <= key <= 57:
        number = key - 48
        print(f"[DEBUG] Selected label number: {number}")

    if key == 110:
        mode = 0
        print("[DEBUG] Mode changed to NORMAL")

    if key == 107:
        mode = 1
        print("[DEBUG] Mode changed to KEYPOINT LOGGING")

    if key == 104:
        mode = 2
        print("[DEBUG] Mode changed to POINT HISTORY LOGGING")

    return number, mode


def clean_label(label):
    return str(label).replace("\ufeff", "").strip()


def load_labels(path):
    label_path = Path(path)

    if not label_path.exists():
        print(f"[WARNING] Label file not found: {label_path.resolve()}")
        return []

    with open(label_path, encoding="utf-8-sig") as f:
        labels = [
            clean_label(row[0])
            for row in csv.reader(f)
            if len(row) > 0 and clean_label(row[0])
        ]

    return labels


def logging_csv(number, mode, landmark_list, point_history_list):
    if mode == 1 and (0 <= number <= 9):
        csv_path = Path("model/keypoint_classifier/keypoint.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"[LOG] Saving keypoint label #{number}")
        print(f"[LOG] Landmark length: {len(landmark_list)}")
        print(f"[LOG] Saved to: {csv_path.resolve()}")

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *landmark_list])

    if mode == 2 and (0 <= number <= 9):
        csv_path = Path("model/point_history_classifier/point_history.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        flatten_point_history = list(itertools.chain.from_iterable(point_history_list))

        print(f"[LOG] Saving point history label #{number}")
        print(f"[LOG] Point history length: {len(flatten_point_history)}")
        print(f"[LOG] Saved to: {csv_path.resolve()}")

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *flatten_point_history])


def overlay_gesture_image(frame, label):
    clean_name = clean_label(label)
    image_path = Path("gesture_images") / f"{clean_name}.png"

    if not image_path.exists():
        print(f"[WARNING] Gesture image not found: {image_path.resolve()}")
        return frame

    gesture_img = cv.imread(str(image_path), cv.IMREAD_UNCHANGED)

    if gesture_img is None:
        print(f"[WARNING] Could not read gesture image: {image_path.resolve()}")
        return frame

    gesture_img = cv.resize(gesture_img, (150, 150))

    h, w = gesture_img.shape[:2]

    x_offset = frame.shape[1] - w - 20
    y_offset = 20

    if y_offset + h > frame.shape[0] or x_offset + w > frame.shape[1]:
        print("[WARNING] Gesture image does not fit on frame.")
        return frame

    if len(gesture_img.shape) == 3 and gesture_img.shape[2] == 4:
        alpha = gesture_img[:, :, 3] / 255.0

        for c in range(3):
            frame[y_offset:y_offset + h, x_offset:x_offset + w, c] = (
                alpha * gesture_img[:, :, c]
                + (1 - alpha) * frame[y_offset:y_offset + h, x_offset:x_offset + w, c]
            )
    else:
        frame[y_offset:y_offset + h, x_offset:x_offset + w] = gesture_img[:, :, :3]

    return frame


def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_point = []

    for landmark in landmarks:
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)

        landmark_point.append([landmark_x, landmark_y])

    return landmark_point


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)

    base_x, base_y = temp_landmark_list[0]

    for index in range(len(temp_landmark_list)):
        temp_landmark_list[index][0] -= base_x
        temp_landmark_list[index][1] -= base_y

    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))

    max_value = max(list(map(abs, temp_landmark_list)))

    if max_value == 0:
        return temp_landmark_list

    temp_landmark_list = [n / max_value for n in temp_landmark_list]

    return temp_landmark_list


def draw_landmarks(image, landmark_point):
    connections = [
        (2, 3), (3, 4),
        (5, 6), (6, 7), (7, 8),
        (9, 10), (10, 11), (11, 12),
        (13, 14), (14, 15), (15, 16),
        (17, 18), (18, 19), (19, 20),
        (0, 1), (1, 2), (2, 5), (5, 9),
        (9, 13), (13, 17), (17, 0)
    ]

    for start, end in connections:
        if start < len(landmark_point) and end < len(landmark_point):
            cv.line(
                image,
                tuple(landmark_point[start]),
                tuple(landmark_point[end]),
                (255, 255, 255),
                2,
            )
            cv.line(
                image,
                tuple(landmark_point[start]),
                tuple(landmark_point[end]),
                (0, 0, 0),
                1,
            )

    for index, (x, y) in enumerate(landmark_point):
        radius = 8 if index in [4, 8, 12, 16, 20] else 5

        cv.circle(image, (x, y), radius, (255, 255, 255), -1)
        cv.circle(image, (x, y), radius, (0, 0, 0), 1)

    return image


def draw_info(image, fps, mode, number):
    cv.putText(
        image,
        f"FPS:{fps}",
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
    )

    mode_text = "NORMAL"

    if mode == 1:
        mode_text = "KEYPOINT LOGGING"
    elif mode == 2:
        mode_text = "POINT HISTORY LOGGING"

    cv.putText(
        image,
        f"MODE: {mode_text}",
        (10, 70),
        cv.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    if 0 <= number <= 9:
        cv.putText(
            image,
            f"NUM:{number}",
            (10, 100),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )

    cv.putText(
        image,
        "Press k = keypoint mode | 0-9 = save label | n = normal | ESC = exit",
        (10, image.shape[0] - 20),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )

    return image


if __name__ == "__main__":
    main()
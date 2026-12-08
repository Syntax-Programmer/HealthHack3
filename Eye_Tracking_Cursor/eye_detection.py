
import cv2
import mediapipe as mp
import numpy as np
import time


class EyeDetector:

    def __init__(self, model_path="face_landmarker.task"):

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1
        )

        self.detector = (
            mp.tasks.vision.FaceLandmarker
            .create_from_options(options)
        )

        self.start_time = time.perf_counter()
        self.last_timestamp = -1

        self.eyes = [
            (468, 33, 133, 159, 145),
            (473, 362, 263, 386, 374)
        ]

        self.left_eye_ear = [33, 160, 158, 133, 153, 144]
        self.right_eye_ear = [362, 385, 387, 263, 373, 380]

        # Blink settings
        self.ear_threshold = 0.19
        self.min_blink_duration = 0.06
        self.max_blink_duration = 0.45

        # Long blink settings
        self.long_blink_duration = 1.2

        self.is_blinking = False
        self.blink_start_time = None

        self.blink_detected = False
        self.long_blink_detected = False

        self.eye_aspect_ratio = None
        self.last_blink_time = 0
        self.last_blink_duration = 0

        self.blink_cooldown = 0.25

    def calculate_ear(self, landmarks, eye_indices):

        points = []

        for index in eye_indices:
            point = landmarks[index]

            points.append(
                np.array([point.x, point.y], dtype=float)
            )

        vertical_1 = np.linalg.norm(points[1] - points[5])
        vertical_2 = np.linalg.norm(points[2] - points[4])
        horizontal = np.linalg.norm(points[0] - points[3])

        if horizontal < 0.0001:
            return 0.0

        return float(
            (vertical_1 + vertical_2) / (2.0 * horizontal)
        )

    def detect_blink(self, landmarks):

        left_ear = self.calculate_ear(
            landmarks,
            self.left_eye_ear
        )

        right_ear = self.calculate_ear(
            landmarks,
            self.right_eye_ear
        )

        ear = (left_ear + right_ear) / 2.0

        self.eye_aspect_ratio = ear
        self.blink_detected = False
        self.long_blink_detected = False

        now = time.perf_counter()

        if ear < self.ear_threshold:

            if not self.is_blinking:
                self.blink_start_time = now

            self.is_blinking = True

        else:

            if self.is_blinking:

                duration = (
                    now - self.blink_start_time
                    if self.blink_start_time is not None
                    else 0
                )

                self.last_blink_duration = duration

                # Long blink: pause/resume
                if duration >= self.long_blink_duration:

                    self.long_blink_detected = True

                # Short blink: double/triple blink gestures
                elif (
                    self.min_blink_duration
                    <= duration
                    <= self.max_blink_duration
                    and now - self.last_blink_time
                    >= self.blink_cooldown
                ):

                    self.blink_detected = True
                    self.last_blink_time = now

            self.is_blinking = False
            self.blink_start_time = None

        return ear

    def detect(self, frame):

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            (time.perf_counter() - self.start_time) * 1000
        )

        timestamp = max(
            timestamp,
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp

        result = self.detector.detect_for_video(
            image,
            timestamp
        )

        if not result.face_landmarks:

            self.is_blinking = False
            self.blink_detected = False
            self.long_blink_detected = False
            self.eye_aspect_ratio = None
            self.blink_start_time = None

            return None

        landmarks = result.face_landmarks[0]

        self.detect_blink(landmarks)

        ratios = []

        for iris, c1, c2, lid1, lid2 in self.eyes:

            iris_x = landmarks[iris].x * width
            iris_y = landmarks[iris].y * height

            x1 = landmarks[c1].x * width
            x2 = landmarks[c2].x * width

            y1 = landmarks[lid1].y * height
            y2 = landmarks[lid2].y * height

            left = min(x1, x2)
            right = max(x1, x2)

            top = min(y1, y2)
            bottom = max(y1, y2)

            if right - left < 1 or bottom - top < 1:
                continue

            gaze_x = (iris_x - left) / (right - left)
            gaze_y = (iris_y - top) / (bottom - top)

            ratios.append([gaze_x, gaze_y])

            cv2.circle(
                frame,
                (int(iris_x), int(iris_y)),
                4,
                (0, 255, 0),
                -1
            )

        if not ratios:
            return None

        # Do not return gaze while eyes are closed
        if self.is_blinking:
            return None

        return np.mean(ratios, axis=0)

    def close(self):

        self.detector.close()

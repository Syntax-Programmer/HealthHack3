
import cv2
import numpy as np
import time


def calibrate(camera, eye_detector, screen_width, screen_height):

    values = [0.12, 0.50, 0.88]

    positions = [
        (x, y)
        for y in values
        for x in values
    ]

    eye_points = []
    screen_points = []

    print("\nStarting 9-point calibration")

    for index, (px, py) in enumerate(positions):

        target_x = int(px * screen_width)
        target_y = int(py * screen_height)

        samples = []

        # Phase 1: Show target and allow gaze adjustment
        wait_start = time.perf_counter()

        while time.perf_counter() - wait_start < 2.0:

            frame = camera.get_frame()

            if frame is None:
                continue

            display = cv2.resize(
                frame,
                (screen_width, screen_height)
            )

            cv2.circle(
                display,
                (target_x, target_y),
                18,
                (0, 255, 255),
                -1
            )

            cv2.putText(
                display,
                f"Calibration {index + 1}/9",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display,
                "Look directly at the yellow dot",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("Eye Tracking Mouse", display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                return None, None

        # Phase 2: Collect samples
        sample_start = time.perf_counter()

        while (
            len(samples) < 50
            and time.perf_counter() - sample_start < 5
        ):

            frame = camera.get_frame()

            if frame is None:
                continue

            gaze = eye_detector.detect(frame)

            display = cv2.resize(
                frame,
                (screen_width, screen_height)
            )

            cv2.circle(
                display,
                (target_x, target_y),
                18,
                (0, 255, 0),
                -1
            )

            cv2.putText(
                display,
                f"Collecting {index + 1}/9",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow("Eye Tracking Mouse", display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                return None, None

            if gaze is not None:

                if np.all(np.isfinite(gaze)):
                    samples.append(gaze)

        if len(samples) < 20:

            print(
                f"Calibration failed at point {index + 1}"
            )

            return None, None

        eye_points.append(
            np.median(samples, axis=0)
        )

        screen_points.append([
            target_x,
            target_y
        ])

        print(
            f"Calibration point {index + 1}/9 completed"
        )

    print("\n9-point calibration completed!")

    return (
        np.array(eye_points),
        np.array(screen_points)
    )

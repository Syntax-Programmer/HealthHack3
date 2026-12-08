
import cv2
import pyautogui

from camera import Camera
from eye_detection import EyeDetector
from gaze_tracking import GazeTracker
from calibration import calibrate
from cursor_control import CursorController
from gesture_controller import GestureController
from scroll_controller import ScrollController


# Screen dimensions
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# Initialize components
camera = Camera()
eye_detector = EyeDetector()
gaze_tracker = GazeTracker()

cursor = CursorController(
    smoothing=0.5,
    dwell_time=2.0,
    max_step=45
)

gesture = GestureController(
    gesture_window=0.85,
    cooldown=0.8
)

scroll_controller = ScrollController(
    screen_height=SCREEN_HEIGHT,
    edge_zone=0.12,
    hold_time=0.65,
    scroll_amount=3,
    scroll_interval=0.12
)

paused = False
running = True

WINDOW_NAME = "Eye Tracking Mouse"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)


def set_calibration_window():

    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )


def set_tracking_window():

    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW_NAME,
        480,
        270
    )

    cv2.moveWindow(
        WINDOW_NAME,
        20,
        20
    )


def reset_controls():

    cursor.reset_dwell()
    gesture.reset()
    scroll_controller.reset()


def perform_calibration():

    eye_points, screen_points = calibrate(
        camera,
        eye_detector,
        SCREEN_WIDTH,
        SCREEN_HEIGHT
    )

    if eye_points is None:
        return False

    gaze_tracker.calibrate(
        eye_points,
        screen_points
    )

    reset_controls()
    cursor.reset_position()

    eye_detector.blink_detected = False
    eye_detector.long_blink_detected = False

    return True


def perform_gesture(action):

    if action == "single_click":

        pyautogui.click()

        print("Double blink: Single click")

    elif action == "double_click":

        pyautogui.doubleClick(
            interval=0.15
        )

        print("Triple blink: Double click")


try:

    print("\nEYE CONTROLLED COMPUTER SYSTEM")

    print("Starting camera...")

    set_calibration_window()

    if not perform_calibration():

        raise RuntimeError(
            "Calibration failed. Please restart."
        )

    set_tracking_window()

    print("\nEye tracking started!")

    print("""
    CONTROLS

    SPACE = Pause / Resume
    V     = Enable / Disable eye scrolling
    D     = Enable / Disable dwell clicking
    M     = Change dwell click mode
    C     = Recalibrate
    F1    = Test single click
    F2    = Test double click
    Q     = Quit

    EYE GESTURES

    Double blink = Single click
    Triple blink = Double click
    Long blink   = Pause / Resume
    """)

    while running:

        frame = camera.get_frame()

        if frame is None:
            print("Camera frame not received.")
            break

        height, width = frame.shape[:2]

        # Always run eye detection so long blink
        # can resume the system when it is paused.
        gaze = eye_detector.detect(frame)

        # Long blink toggles pause/resume
        if eye_detector.long_blink_detected:

            paused = not paused

            reset_controls()

            print(
                "Long blink detected. Paused:",
                paused
            )

        if not paused:

            blink_event = eye_detector.blink_detected

            if gaze is not None:

                screen_position = (
                    gaze_tracker.get_screen_position(gaze)
                )

                if screen_position is not None:

                    position = cursor.move(
                        screen_position
                    )

                    # Optional dwell click
                    clicked = cursor.dwell_click(position)

                    if clicked:
                        print("Dwell click performed")

                    # Eye scrolling
                    scrolling_direction = (
                        scroll_controller.update(
                            screen_position
                        )
                    )

                    # Do not process click gestures
                    # while active scrolling is occurring.
                    if scroll_controller.is_scrolling:

                        gesture.reset()

                    else:

                        action = gesture.update(
                            blink_event
                        )

                        if action is not None:
                            perform_gesture(action)

                else:

                    cursor.reset_dwell()
                    scroll_controller.reset()
                    gesture.reset()

            else:

                cursor.reset_dwell()
                scroll_controller.reset()
                gesture.reset()

        else:

            # While paused, do not move the cursor,
            # click, or scroll.
            reset_controls()

        # Camera preview
        display = frame.copy()

        status = "PAUSED" if paused else "TRACKING"

        scroll_status = (
            "ON" if scroll_controller.enabled else "OFF"
        )

        cv2.putText(
            display,
            f"Status: {status}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Eye Scroll: {scroll_status}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

        cv2.putText(
            display,
            f"Pending Blinks: {gesture.get_pending_count()}",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1
        )

        cv2.putText(
            display,
            "Long Blink: Pause / Resume",
            (15, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1
        )

        cv2.putText(
            display,
            "SPACE: Pause | V: Scroll | C: Calibrate",
            (15, height - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1
        )

        cv2.putText(
            display,
            "D: Dwell | M: Mode | Q: Quit",
            (15, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            WINDOW_NAME,
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):

            running = False

        elif key == ord(' '):

            paused = not paused

            reset_controls()

            print("Paused:", paused)

        elif key == ord('v'):

            enabled = scroll_controller.toggle()

            print("Eye scrolling:", enabled)

        elif key == ord('d'):

            enabled = cursor.toggle_dwell()

            print("Dwell clicking:", enabled)

        elif key == ord('m'):

            mode = cursor.toggle_click_mode()

            print("Dwell click mode:", mode)

        elif key == ord('c'):

            paused = True

            reset_controls()

            set_calibration_window()

            success = perform_calibration()

            set_tracking_window()

            paused = False

            print(
                "Calibration successful:",
                success
            )

        elif key == 0x70:  # F1

            if not paused:
                pyautogui.click()
                print("Test single click")

        elif key == 0x71:  # F2

            if not paused:
                pyautogui.doubleClick(interval=0.15)
                print("Test double click")

finally:

    camera.release()
    eye_detector.close()

    cv2.destroyAllWindows()

    print("Application closed.")

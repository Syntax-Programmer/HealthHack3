
import pyautogui
import numpy as np
import time


class CursorController:

    def __init__(
        self,
        smoothing=0.35,
        dwell_time=2.0,
        max_step=45
    ):

        self.screen_width, self.screen_height = pyautogui.size()

        self.smoothing = smoothing
        self.dwell_time = dwell_time
        self.max_step = max_step

        self.x, self.y = pyautogui.position()

        self.click_mode = "single"
        self.dwell_enabled = False

        self.dwell_start = None
        self.dwell_anchor = None
        self.dwell_radius = 25

        self.armed = True
        self.last_gaze = None

        pyautogui.FAILSAFE = True

        # Remove unnecessary delay after mouse actions
        pyautogui.PAUSE = 0.03

    def move(self, position):

        target = np.array(position, dtype=float)

        # Keep cursor inside screen boundaries
        target[0] = np.clip(
            target[0], 0, self.screen_width - 1
        )

        target[1] = np.clip(
            target[1], 0, self.screen_height - 1
        )

        current = np.array(
            [self.x, self.y],
            dtype=float
        )

        difference = target - current
        distance = np.linalg.norm(difference)

        # Ignore tiny movements to reduce shaking
        if distance < 1.5:
            return current

        # Apply faster smoothing
        movement = difference * self.smoothing

        # Limit maximum movement per frame
        movement_length = np.linalg.norm(movement)

        if movement_length > self.max_step:

            movement = (
                movement / movement_length
            ) * self.max_step

        new_position = current + movement

        self.x = float(new_position[0])
        self.y = float(new_position[1])

        # Move mouse immediately
        pyautogui.moveTo(
            int(self.x),
            int(self.y),
            duration=0
        )

        return np.array([self.x, self.y])

    def toggle_dwell(self):

        self.dwell_enabled = not self.dwell_enabled

        self.reset_dwell()

        return self.dwell_enabled

    def toggle_click_mode(self):

        if self.click_mode == "single":
            self.click_mode = "double"
        else:
            self.click_mode = "single"

        self.reset_dwell()

        return self.click_mode

    def dwell_click(self, position):

        if not self.dwell_enabled:
            self.reset_dwell()
            return False

        current = np.array(position, dtype=float)
        now = time.perf_counter()

        if not self.armed:

            if (
                self.dwell_anchor is not None
                and np.linalg.norm(
                    current - self.dwell_anchor
                ) > self.dwell_radius
            ):

                self.armed = True
                self.reset_dwell()

            else:
                return False

        if self.dwell_anchor is None:

            self.dwell_anchor = current.copy()
            self.dwell_start = now

            return False

        distance = np.linalg.norm(
            current - self.dwell_anchor
        )

        if distance > self.dwell_radius:

            self.dwell_anchor = current.copy()
            self.dwell_start = now

            return False

        if now - self.dwell_start >= self.dwell_time:

            if self.click_mode == "single":
                pyautogui.click()
            else:
                pyautogui.doubleClick(interval=0.15)

            self.armed = False

            return True

        return False

    def get_dwell_progress(self):

        if (
            self.dwell_start is None
            or not self.dwell_enabled
        ):
            return 0.0

        elapsed = (
            time.perf_counter() - self.dwell_start
        )

        return min(
            elapsed / self.dwell_time,
            1.0
        )

    def reset_dwell(self):

        self.dwell_start = None
        self.dwell_anchor = None

    def reset_position(self):

        self.x, self.y = pyautogui.position()

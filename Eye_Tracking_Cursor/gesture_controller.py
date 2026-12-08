
import time


class GestureController:

    def __init__(self, gesture_window=0.85, cooldown=0.8):

        self.gesture_window = gesture_window
        self.cooldown = cooldown

        self.blink_count = 0
        self.last_blink_time = 0
        self.last_action_time = 0

    def reset(self):
        self.blink_count = 0
        self.last_blink_time = 0

    def _resolve_gesture(self):

        count = self.blink_count
        self.reset()

        if count not in (2, 3):
            return None

        now = time.perf_counter()

        if now - self.last_action_time < self.cooldown:
            return None

        self.last_action_time = now

        if count == 2:
            return "single_click"

        if count == 3:
            return "double_click"

        return None

    def update(self, blink_detected=False):

        now = time.perf_counter()
        action = None

        if (
            self.blink_count > 0
            and now - self.last_blink_time > self.gesture_window
        ):
            action = self._resolve_gesture()

        if blink_detected:

            if self.blink_count == 0:
                self.blink_count = 1

            elif now - self.last_blink_time <= self.gesture_window:
                self.blink_count += 1

            else:
                self.blink_count = 1

            self.last_blink_time = now

        return action

    def get_pending_count(self):
        return self.blink_count

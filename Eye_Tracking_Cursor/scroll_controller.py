
import time
import pyautogui


class ScrollController:

    def __init__(
        self,
        screen_height,
        edge_zone=0.12,
        hold_time=0.65,
        scroll_amount=3,
        scroll_interval=0.12
    ):

        self.screen_height = screen_height
        self.edge_zone = edge_zone
        self.hold_time = hold_time
        self.scroll_amount = scroll_amount
        self.scroll_interval = scroll_interval

        self.enabled = True

        self.direction = None
        self.gaze_start_time = None
        self.last_scroll_time = 0

        self.is_scrolling = False

    def reset(self):

        self.direction = None
        self.gaze_start_time = None
        self.is_scrolling = False

    def toggle(self):

        self.enabled = not self.enabled
        self.reset()

        return self.enabled

    def update(self, screen_position):

        self.is_scrolling = False

        if not self.enabled or screen_position is None:
            self.reset()
            return None

        y = float(screen_position[1])

        top_limit = self.screen_height * self.edge_zone
        bottom_limit = self.screen_height * (1 - self.edge_zone)

        # Determine intentional gaze direction
        if y <= top_limit:
            new_direction = "up"

        elif y >= bottom_limit:
            new_direction = "down"

        else:
            self.reset()
            return None

        now = time.perf_counter()

        # Start or continue a gaze gesture
        if new_direction != self.direction:

            self.direction = new_direction
            self.gaze_start_time = now
            self.last_scroll_time = now

            return None

        # Wait until the user holds gaze at the edge
        if (
            self.gaze_start_time is None
            or now - self.gaze_start_time < self.hold_time
        ):
            return None

        self.is_scrolling = True

        # Control scrolling speed
        if now - self.last_scroll_time >= self.scroll_interval:

            if self.direction == "up":
                pyautogui.scroll(self.scroll_amount)

            elif self.direction == "down":
                pyautogui.scroll(-self.scroll_amount)

            self.last_scroll_time = now

        return self.direction

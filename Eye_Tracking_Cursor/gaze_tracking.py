
import numpy as np


class GazeTracker:

    def __init__(self):
        self.coefficients = None

    def create_features(self, points):

        x = points[:, 0]
        y = points[:, 1]

        return np.column_stack([
            x,
            y,
            x * y,
            x * x,
            y * y,
            np.ones(len(x))
        ])

    def calibrate(self, eye_points, screen_points):

        X = np.asarray(eye_points, dtype=float)
        Y = np.asarray(screen_points, dtype=float)

        if len(X) < 9:
            raise ValueError(
                "At least 9 calibration points are required."
            )

        features = self.create_features(X)

        self.coefficients, _, _, _ = np.linalg.lstsq(
            features,
            Y,
            rcond=None
        )

    def get_screen_position(self, gaze):

        if self.coefficients is None:
            return None

        point = np.asarray(gaze, dtype=float).reshape(1, 2)

        features = self.create_features(point)

        position = features @ self.coefficients

        return position[0]

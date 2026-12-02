"""3D head pose estimation via warm-started solvePnP on rigid facial landmarks."""

from __future__ import annotations

import cv2
import numpy as np

from eyetrack.contracts import HeadPose

# Canonical 3D facial model (mm) aligned to OpenCV camera axes when user faces camera:
#   +X = image right (subject's left), +Y = image down, +Z = deeper into head (away from camera).
# Matches PNP_LANDMARK_INDICES = (1, 168, 33, 263, 61, 291, 152).
CANONICAL_FACE_3D_MM = np.array(
    [
        [0.0, 0.0, 0.0],       # 1: Nose tip
        [0.0, -35.0, 18.0],    # 168: Nasion / bridge between eyes
        [-45.0, -32.0, 32.0],  # 33: Subject right eye outer corner
        [45.0, -32.0, 32.0],   # 263: Subject left eye outer corner
        [-26.0, 32.0, 22.0],   # 61: Subject right mouth corner
        [26.0, 32.0, 22.0],    # 291: Subject left mouth corner
        [0.0, 68.0, 24.0],     # 152: Chin
    ],
    dtype=np.float64,
)


def rotation_matrix_to_head_angles(R: np.ndarray) -> tuple[float, float, float]:
    """Convert 3x3 rotation matrix R (face -> camera) to (yaw_deg, pitch_deg, roll_deg).

    Sign convention:
      - yaw_deg   > 0: subject turns/faces to their right (image left)
      - pitch_deg > 0: subject tilts head up
      - roll_deg  > 0: subject tilts left ear down / right ear up (image clockwise)
    """
    # Using intrinsic XYZ decomposition matching R = Rz(roll) @ Ry(yaw) @ Rx(pitch_raw)
    # Note: for R = Rz(r) * Ry(y) * Rx(p): R[2,0] = -sin(y) ... wait:
    # Let's use cv2.RQDecomp3x3 or direct atan2 on R = Rz @ Ry @ Rx:
    # In R = Rz(r) * Ry(y) * Rx(p):
    #   R[2,0] = -sin(y), R[2,1] = cos(y)*sin(p), R[2,2] = cos(y)*cos(p)
    #   R[1,0] = sin(r)*cos(y), R[0,0] = cos(r)*cos(y)
    #Wait: let's check signs! With R_y(+psi): R[0,2] = +sin(psi), R[2,0] = -sin(psi).
    # For nose tip at (0,0,-60) relative to head center, R_y(+psi)*(0,0,-60) -> (-60*sin(psi), 0, -60*cos(psi)):
    # X < 0 (image left = subject's right)! So psi = +yaw!
    # And for R_x(+phi): R[1,2] = -sin(phi), R[2,1] = +sin(phi).
    # Nose (0,0,-60) -> (0, +60*sin(phi), -60*cos(phi)). Looking UP gives Y < 0 => sin(phi) < 0 => pitch = -phi!
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    cy = float(np.sqrt(max(0.0, 1.0 - sy * sy)))
    if cy > 1e-6:
        yaw_rad = float(np.arctan2(sy, cy))
        pitch_raw = float(np.arctan2(R[2, 1], R[2, 2]))
        roll_rad = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        yaw_rad = float(np.arctan2(sy, cy))
        pitch_raw = float(np.arctan2(-R[1, 2], R[1, 1]))
        roll_rad = 0.0

    yaw_deg = float(np.degrees(yaw_rad))
    pitch_deg = float(-np.degrees(pitch_raw))
    roll_deg = float(np.degrees(roll_rad))
    return yaw_deg, pitch_deg, roll_deg


class HeadPoseEstimator:
    """Estimates 3D head orientation and distance from facial landmarks."""

    def __init__(
        self,
        *,
        focal_length_px: float | None = None,
        dist_coeffs: np.ndarray | None = None,
    ) -> None:
        self._focal_length_px = focal_length_px
        self._dist_coeffs = (
            dist_coeffs.astype(np.float64) if dist_coeffs is not None else np.zeros((4, 1), dtype=np.float64)
        )
        self._prev_rvec: np.ndarray | None = None
        self._prev_tvec: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_rvec = None
        self._prev_tvec = None

    def estimate(
        self,
        pnp_points_px: np.ndarray | None,
        *,
        image_width: int,
        image_height: int,
    ) -> HeadPose:
        """Estimate 3D head pose from 7 2D facial landmark coordinates."""
        if pnp_points_px is None or pnp_points_px.shape != (len(CANONICAL_FACE_3D_MM), 2):
            self.reset()
            return HeadPose(valid=False)

        fx = float(self._focal_length_px) if self._focal_length_px else float(max(image_width, image_height))
        cx = float(image_width) * 0.5
        cy = float(image_height) * 0.5
        cam_matrix = np.array(
            [
                [fx, 0.0, cx],
                [0.0, fx, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        img_pts = pnp_points_px.astype(np.float64)
        use_guess = self._prev_rvec is not None and self._prev_tvec is not None
        rvec_init = self._prev_rvec.copy() if use_guess and self._prev_rvec is not None else None
        tvec_init = self._prev_tvec.copy() if use_guess and self._prev_tvec is not None else None

        ok, rvec, tvec = cv2.solvePnP(
            CANONICAL_FACE_3D_MM,
            img_pts,
            cam_matrix,
            self._dist_coeffs,
            rvec=rvec_init,
            tvec=tvec_init,
            useExtrinsicGuess=use_guess,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            self.reset()
            return HeadPose(valid=False)

        # Guard against rare PnP back-facing flip (z should be strictly positive in front of camera)
        if float(tvec[2, 0]) <= 50.0:
            ok, rvec, tvec = cv2.solvePnP(
                CANONICAL_FACE_3D_MM,
                img_pts,
                cam_matrix,
                self._dist_coeffs,
                flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or float(tvec[2, 0]) <= 50.0:
                self.reset()
                return HeadPose(valid=False)

        proj, _ = cv2.projectPoints(CANONICAL_FACE_3D_MM, rvec, tvec, cam_matrix, self._dist_coeffs)
        reproj_err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))

        R, _ = cv2.Rodrigues(rvec)
        yaw_deg, pitch_deg, roll_deg = rotation_matrix_to_head_angles(R)

        # Reject implausible angles or huge reprojection error
        if abs(yaw_deg) > 85.0 or abs(pitch_deg) > 85.0 or reproj_err > max(25.0, image_width * 0.06):
            self.reset()
            return HeadPose(valid=False, reprojection_error_px=reproj_err)

        self._prev_rvec = rvec
        self._prev_tvec = tvec
        conf = float(np.clip(1.0 - reproj_err / max(15.0, image_width * 0.03), 0.1, 1.0))

        return HeadPose(
            valid=True,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            tvec_mm=(float(tvec[0, 0]), float(tvec[1, 0]), float(tvec[2, 0])),
            rvec=(float(rvec[0, 0]), float(rvec[1, 0]), float(rvec[2, 0])),
            reprojection_error_px=reproj_err,
            confidence=conf,
        )

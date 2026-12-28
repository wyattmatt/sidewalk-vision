import math
from typing import Any

import numpy as np

from ultralytics.trackers.bot_sort import BOTrack
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.trackers.track_tracker import TRACKTRACK
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYWH


DEFAULT_REFERENCE_FPS = 30.0


class TimeAwareKalmanFilterXYWH(KalmanFilterXYWH):
    def __init__(self) -> None:
        super().__init__()
        self.time_step = 1.0

    def set_time_step(self, time_step: float) -> None:
        if not math.isfinite(time_step) or time_step <= 0:
            raise ValueError("Kalman time step must be a finite positive number.")
        self.time_step = time_step

    def predict(
        self, mean: np.ndarray, covariance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        motion_mat = self._motion_matrix()
        motion_cov = self._motion_covariance(mean)
        predicted_mean = np.dot(mean, motion_mat.T)
        predicted_covariance = (
            np.linalg.multi_dot((motion_mat, covariance, motion_mat.T)) + motion_cov
        )
        return predicted_mean, predicted_covariance

    def multi_predict(
        self, mean: np.ndarray, covariance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        motion_mat = self._motion_matrix()
        motion_cov = self._multi_motion_covariance(mean)
        predicted_mean = np.dot(mean, motion_mat.T)
        left = np.dot(motion_mat, covariance).transpose((1, 0, 2))
        predicted_covariance = np.dot(left, motion_mat.T) + motion_cov
        return predicted_mean, predicted_covariance

    def _motion_matrix(self) -> np.ndarray:
        motion_mat = np.eye(8)
        for index in range(4):
            motion_mat[index, index + 4] = self.time_step
        return motion_mat

    def _motion_covariance(self, mean: np.ndarray) -> np.ndarray:
        std_position = [
            self._std_weight_position * mean[2],
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[2],
            self._std_weight_position * mean[3],
        ]
        std_velocity = [
            self._std_weight_velocity * mean[2],
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[2],
            self._std_weight_velocity * mean[3],
        ]
        return np.diag(np.square(np.r_[std_position, std_velocity]) * self.time_step)

    def _multi_motion_covariance(self, mean: np.ndarray) -> np.ndarray:
        std_position = [
            self._std_weight_position * mean[:, 2],
            self._std_weight_position * mean[:, 3],
            self._std_weight_position * mean[:, 2],
            self._std_weight_position * mean[:, 3],
        ]
        std_velocity = [
            self._std_weight_velocity * mean[:, 2],
            self._std_weight_velocity * mean[:, 3],
            self._std_weight_velocity * mean[:, 2],
            self._std_weight_velocity * mean[:, 3],
        ]
        variances = np.square(
            np.stack([*std_position, *std_velocity], axis=1)
        ) * self.time_step
        motion_cov = np.zeros((len(mean), 8, 8))
        motion_cov[:, range(8), range(8)] = variances
        return motion_cov


class TimeAwareTrackTrack(TRACKTRACK):
    reference_fps = DEFAULT_REFERENCE_FPS
    frame_timestamp: float | None = None

    def __init__(self, args: Any) -> None:
        super().__init__(args)
        self.kalman_filter = TimeAwareKalmanFilterXYWH()
        self._last_update_time: float | None = None
        BOTrack.shared_kalman = self.kalman_filter

    def update(
        self,
        results: Any,
        img: np.ndarray | None = None,
        dets_del: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        now = self.frame_timestamp
        if now is None or not math.isfinite(now):
            raise RuntimeError("A frame timestamp is required for Kalman prediction.")
        if self._last_update_time is None:
            time_step = 1.0
        else:
            time_step = (now - self._last_update_time) * self.reference_fps
        self.kalman_filter.set_time_step(time_step)
        updated_tracks = super().update(results, img, dets_del, **kwargs)
        self._last_update_time = now
        return updated_tracks


def register_time_aware_tracker(reference_fps: float) -> None:
    if not math.isfinite(reference_fps) or reference_fps <= 0:
        raise ValueError("Reference frame rate must be a finite positive number.")
    TimeAwareTrackTrack.reference_fps = reference_fps
    TRACKER_MAP["tracktrack"] = TimeAwareTrackTrack


def set_tracking_frame_timestamp(timestamp: float) -> None:
    if not math.isfinite(timestamp):
        raise ValueError("Frame timestamp must be finite.")
    TimeAwareTrackTrack.frame_timestamp = timestamp

import unittest

import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTrack
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYWH
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

from kalman_tracking import (
    TimeAwareKalmanFilterXYWH,
    TimeAwareTrackTrack,
    register_time_aware_tracker,
    set_tracking_frame_timestamp,
)


class TimeAwareKalmanFilterTests(unittest.TestCase):
    def test_one_frame_step_matches_ultralytics_filter(self):
        default_filter = KalmanFilterXYWH()
        time_aware_filter = TimeAwareKalmanFilterXYWH()
        mean = np.array([100.0, 80.0, 40.0, 20.0, 3.0, 2.0, 0.0, 0.0])
        covariance = np.eye(8)
        batch_mean = mean[np.newaxis, :]
        batch_covariance = covariance[np.newaxis, :, :]

        expected_mean, expected_covariance = default_filter.multi_predict(
            batch_mean, batch_covariance
        )
        actual_mean, actual_covariance = time_aware_filter.multi_predict(
            batch_mean, batch_covariance
        )

        np.testing.assert_allclose(actual_mean, expected_mean)
        np.testing.assert_allclose(actual_covariance, expected_covariance)

    def test_prediction_scales_motion_by_elapsed_frame_time(self):
        kalman_filter = TimeAwareKalmanFilterXYWH()
        mean = np.array([[100.0, 80.0, 40.0, 20.0, 3.0, 2.0, 0.0, 0.0]])
        covariance = np.eye(8)[np.newaxis, :, :]

        kalman_filter.set_time_step(2.0)
        predicted_mean, predicted_covariance = kalman_filter.multi_predict(
            mean, covariance
        )

        self.assertEqual(predicted_mean[0, 0], 106.0)
        self.assertEqual(predicted_mean[0, 1], 84.0)
        self.assertGreater(predicted_covariance[0, 0, 0], covariance[0, 0, 0])

    def test_multi_object_prediction_scales_each_object(self):
        kalman_filter = TimeAwareKalmanFilterXYWH()
        mean = np.array(
            [
                [100.0, 80.0, 40.0, 20.0, 3.0, 2.0, 0.0, 0.0],
                [20.0, 30.0, 10.0, 8.0, -2.0, 1.0, 0.0, 0.0],
            ]
        )
        covariance = np.repeat(np.eye(8)[np.newaxis, :, :], 2, axis=0)

        kalman_filter.set_time_step(2.0)
        predicted_mean, predicted_covariance = kalman_filter.multi_predict(
            mean, covariance
        )

        np.testing.assert_allclose(predicted_mean[:, :2], [[106.0, 84.0], [16.0, 32.0]])
        self.assertEqual(predicted_covariance.shape, (2, 8, 8))

    def test_time_step_must_be_finite_and_positive(self):
        kalman_filter = TimeAwareKalmanFilterXYWH()
        for time_step in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(time_step=time_step):
                with self.assertRaises(ValueError):
                    kalman_filter.set_time_step(time_step)

    def test_tracker_uses_elapsed_frame_time(self):
        original_tracker = TRACKER_MAP["tracktrack"]
        original_shared_kalman = BOTrack.shared_kalman
        config = YAML.load(check_yaml("tracktrack.yaml"))
        tracker = TimeAwareTrackTrack(IterableSimpleNamespace(**config))

        def detection(left):
            boxes = Boxes(
                torch.tensor([[left, 100.0, left + 40.0, 160.0, 0.95, 2.0]]),
                orig_shape=(480, 640),
            )
            return boxes.numpy()

        try:
            register_time_aware_tracker(30.0)
            set_tracking_frame_timestamp(100.0)
            tracker.update(detection(100), None)
            set_tracking_frame_timestamp(100.0 + 2.0 / 30.0)
            tracker.update(detection(104), None)

            self.assertAlmostEqual(tracker.kalman_filter.time_step, 2.0)
            self.assertEqual(len(tracker.tracked_stracks), 1)
        finally:
            TRACKER_MAP["tracktrack"] = original_tracker
            BOTrack.shared_kalman = original_shared_kalman
            TimeAwareTrackTrack.frame_timestamp = None


if __name__ == "__main__":
    unittest.main()

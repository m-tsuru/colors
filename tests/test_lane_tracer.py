# 標準ライブラリのunittestを使用し、pytest専用の提案は適用しない。
# ruff: noqa: PT009, PT027
from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np

import colors
from example import lane_tracer


def make_frame(
    centers: tuple[int, ...] = (80, 240),
    width: int = 320,
    height: int = 240,
) -> np.ndarray:
    frame = np.full((height, width, 3), 255, dtype=np.uint8)
    half_width = max(1, width // 80)
    for cx in centers:
        cv2.rectangle(
            frame,
            (cx - half_width, 0),
            (cx + half_width, height - 1),
            (0, 0, 0),
            -1,
        )
    return frame


class MotorConfigTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # 実機で調整する設定と、制御ロジックのテスト用設定を分ける。
        self.enterContext(patch.object(lane_tracer, "LEFT_MOTOR_SCALE", new=1.0))
        self.enterContext(patch.object(lane_tracer, "RIGHT_MOTOR_SCALE", new=0.9))


class LaneDetectionTests(MotorConfigTestCase):
    def test_two_centroids_and_midpoint(self) -> None:
        detection = lane_tracer.detect_lane(make_frame())
        self.assertEqual(detection.roi_box, (0, 144, 320, 216))
        self.assertEqual(tuple(blob.x for blob in detection.centroids), (80, 240))
        self.assertEqual(tuple(blob.y for blob in detection.centroids), (179.5, 179.5))
        self.assertEqual(detection.midpoint, (160, 179.5))
        self.assertAlmostEqual(detection.normalized_x, 160 / 319)
        self.assertAlmostEqual(detection.error, 160 / 319 - 0.5)

    def test_short_noise_is_removed_before_area_ranking(self) -> None:
        frame = make_frame()
        cv2.rectangle(frame, (150, 165), (158, 174), (0, 0, 0), -1)
        frame[180, 180] = 0
        detection = lane_tracer.detect_lane(frame)
        self.assertEqual(len(colors.find_blob_centroids(detection.mask)), 2)
        self.assertEqual(detection.candidate_count, 2)
        self.assertEqual(tuple(blob.x for blob in detection.centroids), (80, 240))
        self.assertEqual(detection.mask[180 - 144, 180], 0)

    def test_selects_largest_two_line_candidates(self) -> None:
        frame = make_frame(())
        frame[:, 58:63] = 0
        frame[:, 156:165] = 0
        frame[:, 254:267] = 0
        detection = lane_tracer.detect_lane(frame)
        self.assertEqual(detection.candidate_count, 3)
        self.assertEqual(tuple(blob.x for blob in detection.centroids), (160, 260))

    def test_large_dark_background_is_not_selected_as_a_line(self) -> None:
        # 提示されたマスクを模し、広い左背景と、途中から見える左線・右線を作る。
        for scale in (1, 2):
            with self.subTest(scale=scale):
                frame = make_frame((), 320 * scale, 240 * scale)
                for points in (
                    ((0, 144), (108, 144), (22, 215), (0, 215)),
                    ((147, 180), (155, 180), (138, 215), (130, 215)),
                    ((234, 154), (241, 154), (255, 215), (247, 215)),
                ):
                    polygon = np.array(points, dtype=np.int32) * scale
                    cv2.fillPoly(frame, [polygon], (0, 0, 0))
                roi = frame[144 * scale : 216 * scale]
                raw_blobs = colors.find_blob_centroids(
                    cv2.inRange(roi, (0, 0, 0), (70, 70, 70)),
                )
                self.assertEqual(len(raw_blobs), 3)
                self.assertLess(raw_blobs[0].x, 64 * scale)
                detection = lane_tracer.detect_lane(frame)
                self.assertEqual(detection.candidate_count, 2)
                self.assertEqual(len(detection.centroids), 2)
                self.assertGreater(detection.centroids[0].x, 128 * scale)
                self.assertGreater(detection.centroids[1].x, 230 * scale)
                self.assertEqual(detection.mask[10 * scale, 10 * scale], 0)

    def test_background_and_one_line_are_not_treated_as_two_lines(self) -> None:
        frame = make_frame((240,))
        frame[:, :100] = 0
        detection = lane_tracer.detect_lane(frame)
        self.assertEqual(detection.candidate_count, 1)
        self.assertEqual(tuple(blob.x for blob in detection.centroids), (240,))
        self.assertIsNone(detection.midpoint)

    def test_horizontal_dark_region_is_rejected(self) -> None:
        frame = make_frame()
        frame[165:180, 100:210] = 0
        detection = lane_tracer.detect_lane(frame)
        self.assertEqual(tuple(blob.x for blob in detection.centroids), (80, 240))
        self.assertEqual(detection.mask[25, 150], 0)

    def test_midpoint_is_not_weighted_by_area(self) -> None:
        frame = make_frame((70, 210))
        frame[:, 202:219] = 0
        detection = lane_tracer.detect_lane(frame)
        self.assertGreater(detection.centroids[1].area, detection.centroids[0].area)
        self.assertEqual(detection.midpoint[0], 140)

    def test_roi_separates_lines_connected_outside_window(self) -> None:
        frame = make_frame()
        cv2.line(frame, (80, 110), (240, 110), (0, 0, 0), 5)
        full_mask = cv2.inRange(frame, (0, 0, 0), (70, 70, 70))
        self.assertEqual(len(colors.find_blob_centroids(full_mask)), 1)
        detection = lane_tracer.detect_lane(frame)
        self.assertEqual(tuple(blob.x for blob in detection.centroids), (80, 240))

    def test_crop_offsets_use_full_image_coordinates(self) -> None:
        detection = lane_tracer.detect_lane(
            make_frame((100, 240)),
            (0.2, 0.5, 0.9, 0.95),
        )
        self.assertEqual(detection.roi_box, (64, 120, 288, 228))
        self.assertEqual(detection.midpoint, (170, 173.5))
        self.assertAlmostEqual(detection.normalized_x, 170 / 319)

    def test_normalization_and_control_are_independent_of_resolution(self) -> None:
        for width, height in ((161, 120), (321, 240), (641, 480)):
            with self.subTest(width=width, height=height):
                centers = (round((width - 1) * 0.2), round((width - 1) * 0.7))
                detection = lane_tracer.detect_lane(make_frame(centers, width, height))
                self.assertAlmostEqual(detection.normalized_x, 0.45)
                self.assertAlmostEqual(detection.error, -0.05)
                left, right = lane_tracer.compute_motor_speeds(detection.error)
                self.assertAlmostEqual(left, 0.10)
                self.assertAlmostEqual(right, 0.126)

    def test_black_uses_value_regardless_of_hue_and_excludes_bright_colors(
        self,
    ) -> None:
        frame = make_frame(())
        frame[:, 76:85] = (30, 50, 60)
        frame[:, 236:245] = (60, 10, 20)
        frame[:, 140:180] = (255, 0, 0)
        detection = lane_tracer.detect_lane(frame)
        self.assertEqual(tuple(blob.x for blob in detection.centroids), (80, 240))
        self.assertEqual(detection.mask[20, 160], 0)

    def test_closing_fills_small_holes(self) -> None:
        frame = make_frame()
        frame[170, 80] = 255
        detection = lane_tracer.detect_lane(frame)
        self.assertEqual(detection.mask[170 - 144, 80], 255)

    def test_missing_lines_have_no_target(self) -> None:
        for centers in ((), (80,)):
            with self.subTest(centers=centers):
                detection = lane_tracer.detect_lane(make_frame(centers))
                self.assertEqual(len(detection.centroids), len(centers))
                self.assertIsNone(detection.midpoint)
                self.assertIsNone(detection.normalized_x)
                self.assertIsNone(detection.error)

    def test_overlay_does_not_change_input(self) -> None:
        for centers in ((80, 240), (80,), ()):
            with self.subTest(centers=centers):
                frame = make_frame(centers)
                before = frame.copy()
                annotated = lane_tracer.draw_lane_detection(
                    frame,
                    lane_tracer.detect_lane(frame),
                )
                np.testing.assert_array_equal(frame, before)
                self.assertEqual(annotated.shape, frame.shape)
                self.assertFalse(np.array_equal(annotated, frame))

    def test_invalid_roi_is_rejected(self) -> None:
        for roi in (
            (-0.1, 0, 1, 1),
            (0.8, 0, 0.2, 1),
            (0, 0.9, 1, 0.1),
            (0, 0, 1.1, 1),
        ):
            with self.subTest(roi=roi), self.assertRaises(ValueError):
                lane_tracer.detect_lane(make_frame(), roi)
        with self.assertRaises(ValueError):
            lane_tracer.detect_lane(np.zeros((10, 1, 3), dtype=np.uint8))


class SteeringTests(MotorConfigTestCase):
    def test_normalization_formula_including_endpoints(self) -> None:
        for value, expected in ((100, 0), (200, 0.5), (300, 1)):
            self.assertEqual(
                lane_tracer.normalize_coordinate(value, 100, 300),
                expected,
            )
        for value, minimum, maximum in ((0, 0, 0), (0, 1, 0), (-1, 0, 1), (2, 0, 1)):
            with (
                self.subTest(value=value, minimum=minimum, maximum=maximum),
                self.assertRaises(ValueError),
            ):
                lane_tracer.normalize_coordinate(value, minimum, maximum)

    def test_center_deadband_and_missing_target(self) -> None:
        for error in (0, -0.03, 0.03):
            with self.subTest(error=error):
                left, right = lane_tracer.compute_motor_speeds(error)
                self.assertAlmostEqual(left, 0.12)
                self.assertAlmostEqual(right, 0.108)
        self.assertEqual(lane_tracer.compute_motor_speeds(None), (0, 0))

    def test_straight_line_compensation_can_be_adjusted_or_disabled(self) -> None:
        for scale, expected_right in ((0.8, 0.096), (1.0, 0.12), (1.2, 0.144)):
            with (
                self.subTest(scale=scale),
                patch.object(lane_tracer, "RIGHT_MOTOR_SCALE", new=scale),
            ):
                left, right = lane_tracer.compute_motor_speeds(0)
                self.assertAlmostEqual(left, 0.12)
                self.assertAlmostEqual(right, expected_right)
                self.assertEqual(lane_tracer.compute_motor_speeds(None), (0, 0))

    def test_compensation_respects_speed_limit(self) -> None:
        with (
            patch.object(lane_tracer, "LEFT_MOTOR_SCALE", new=2.0),
            patch.object(lane_tracer, "RIGHT_MOTOR_SCALE", new=2.0),
        ):
            self.assertEqual(lane_tracer.compute_motor_speeds(-0.5), (0, 0.2))
            self.assertEqual(lane_tracer.compute_motor_speeds(0.5), (0.2, 0))

    def test_turn_direction_and_speed_limits(self) -> None:
        for error in (-0.5, -0.2, -0.04, 0.04, 0.2, 0.5):
            with self.subTest(error=error):
                left, right = lane_tracer.compute_motor_speeds(error)
                self.assertEqual(left > right, error > 0)
                self.assertGreaterEqual(min(left, right), 0)
                self.assertLessEqual(max(left, right), 0.2)
        for error in (-0.51, 0.51, float("nan")):
            with self.subTest(error=error), self.assertRaises(ValueError):
                lane_tracer.compute_motor_speeds(error)


class TrackingTests(MotorConfigTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.robot = MagicMock()
        self.gpio = MagicMock()
        self.cap = MagicMock()
        rpi = MagicMock()
        rpi.GPIO = self.gpio
        for patcher in (
            patch.dict(sys.modules, {"r3pi": self.robot, "RPi": rpi}),
            patch.object(lane_tracer, "GUI", new=False),
            patch.object(lane_tracer.time, "sleep"),
            patch.object(colors, "open_camera", return_value=self.cap),
            patch.object(cv2, "imshow", side_effect=AssertionError("Unexpected GUI")),
            patch.object(cv2, "waitKey", side_effect=AssertionError("Unexpected GUI")),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_drives_toward_midpoint_then_stops_on_line_loss(self) -> None:
        frames = [
            make_frame(centers)
            for centers in ((80, 240), (68, 228), (92, 252), (80,), ())
        ]
        self.cap.read.side_effect = [(True, frames[0])] * 30 + [
            (True, frame) for frame in frames
        ]
        self.gpio.input.side_effect = [0, 1, 1, 1, 1, 1, 0]
        with redirect_stdout(io.StringIO()):
            lane_tracer.main([])
        commands = [
            command
            for command in self.robot.method_calls
            if command[0] in {"left_motor", "right_motor", "stop"}
        ]
        self.assertEqual(commands[0], call.left_motor(0.12))
        self.assertEqual(commands[1][0], "right_motor")
        self.assertAlmostEqual(commands[1].args[0], 0.108)
        self.assertLess(commands[2].args[0], commands[3].args[0])
        self.assertGreater(commands[4].args[0], commands[5].args[0])
        self.assertEqual(commands[6:], [call.stop(), call.stop(), call.stop()])
        self.cap.release.assert_called_once_with()
        self.gpio.cleanup.assert_called_once_with()

    def test_large_position_change_tracks_latest_midpoint(self) -> None:
        frames = [
            make_frame(centers)
            for centers in ((80, 240), (32, 192), (32, 192), (80, 240))
        ]
        self.cap.read.side_effect = [(True, frames[0])] * 30 + [
            (True, frame) for frame in frames
        ]
        self.gpio.input.side_effect = [0, 1, 1, 1, 1, 0]
        output = io.StringIO()
        with redirect_stdout(output):
            lane_tracer.main([])
        commands = [
            command
            for command in self.robot.method_calls
            if command[0] in {"left_motor", "right_motor", "stop"}
        ]
        self.assertEqual(
            [command[0] for command in commands],
            ["left_motor", "right_motor"] * len(frames) + ["stop"],
        )
        self.assertLess(commands[2].args[0], commands[3].args[0])
        self.assertNotIn("STOP:", output.getvalue())

    def test_preview_reports_initial_offset_without_importing_hardware(self) -> None:
        self.cap.read.return_value = (True, make_frame((32, 192)))
        output = io.StringIO()
        with (
            patch.dict(sys.modules, {"RPi": None, "r3pi": None}),
            patch.object(lane_tracer, "show_lane_detection", return_value=True),
            redirect_stdout(output),
        ):
            lane_tracer.main(["--preview"])
        self.assertIn("PREVIEW x_n=0.351", output.getvalue())
        self.assertIn("candidates=2", output.getvalue())
        self.assertIn("area=", output.getvalue())
        self.assertEqual(self.robot.method_calls, [])
        self.assertEqual(self.gpio.method_calls, [])
        self.cap.release.assert_called_once_with()

    def test_failure_or_interrupt_stops_and_releases_resources(self) -> None:
        for warmup_frames, failure in (
            (0, (False, None)),
            (31, (False, None)),
            (31, KeyboardInterrupt()),
        ):
            with self.subTest(warmup_frames=warmup_frames, failure=failure):
                self.robot.reset_mock()
                self.cap.reset_mock()
                self.gpio.reset_mock()
                self.cap.read.side_effect = [(True, make_frame())] * warmup_frames + [
                    failure,
                ]
                self.gpio.input.side_effect = [0, 1, 1]
                error = (
                    KeyboardInterrupt
                    if isinstance(failure, KeyboardInterrupt)
                    else RuntimeError
                )
                with redirect_stdout(io.StringIO()), self.assertRaises(error):
                    lane_tracer.main([])
                self.assertEqual(self.robot.method_calls[-1][0], "stop")
                self.cap.release.assert_called_once_with()
                self.gpio.cleanup.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()

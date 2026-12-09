# 標準ライブラリのunittestを使用する。
# ruff: noqa: PT009, PT027
from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import colors
import cones
import shapes
from example import lane_tracer

CONE_ROWS = (
    (140, 120, 12, 8),
    (180, 121, 12, 8),
    (118, 154, 18, 12),
    (204, 156, 18, 12),
    (90, 190, 26, 20),
    (230, 192, 26, 20),
    (60, 232, 34, 26),
    (265, 233, 34, 26),
)


def draw_cone(
    frame: np.ndarray,
    cx: int,
    base: int,
    size: tuple[int, int],
    *,
    color: tuple[int, int, int] = (0, 0, 255),
) -> None:
    height, width = size
    polygon = np.array(
        (
            (cx, base - height),
            (cx + width // 3, base - 4),
            (cx + width // 2, base - 4),
            (cx + width // 2, base),
            (cx - width // 2, base),
            (cx - width // 2, base - 4),
            (cx - width // 3, base - 4),
        ),
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [polygon], color)


def make_course(shift: int = 0) -> np.ndarray:
    frame = np.full((240, 320, 3), 255, dtype=np.uint8)
    for cx, base, height, width in CONE_ROWS:
        draw_cone(frame, cx + shift, base, (height, width))
    return frame


class ConeDetectionTests(unittest.TestCase):
    def test_chooses_same_depth_pair_at_lookahead(self) -> None:
        detection = cones.detect_cones(make_course())
        self.assertEqual(len(detection.candidates), 8)
        self.assertIsNotNone(detection.pair)
        self.assertEqual(tuple(cone.centroid.x for cone in detection.pair), (90, 230))
        self.assertAlmostEqual(detection.normalized_x, 160 / 319)

    def test_red_ball_and_partial_foreground_cone_are_excluded(self) -> None:
        frame = make_course()
        cv2.circle(frame, (270, 132), 16, (0, 0, 255), -1)
        draw_cone(frame, 30, 253, (40, 30))
        detection = cones.detect_cones(frame)
        self.assertEqual(len(detection.candidates), 8)
        self.assertEqual(detection.mask[132 - 84, 270], 0)
        self.assertEqual(detection.mask[-1, 30], 0)
        self.assertEqual(tuple(cone.centroid.x for cone in detection.pair), (90, 230))

    def test_largest_two_on_same_side_are_not_paired(self) -> None:
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        for item in ((60, 232, 34, 26), (100, 180, 28, 22), (230, 180, 20, 14)):
            draw_cone(frame, item[0], item[1], (item[2], item[3]))
        detection = cones.detect_cones(frame)
        largest = sorted(
            detection.candidates,
            key=lambda cone: cone.centroid.area,
            reverse=True,
        )[:2]
        self.assertEqual(tuple(round(cone.centroid.x) for cone in largest), (60, 100))
        self.assertEqual(
            tuple(round(cone.centroid.x) for cone in detection.pair),
            (100, 230),
        )

    def test_lookahead_selects_a_different_row(self) -> None:
        config = cones.ConeConfig(lookahead_y=0.63)
        detection = cones.detect_cones(make_course(), config)
        self.assertEqual(tuple(cone.centroid.x for cone in detection.pair), (118, 204))

    def test_normalized_midpoint_and_roi_offsets(self) -> None:
        config = cones.ConeConfig(roi=(0.1, 0.4, 0.95, 0.95))
        for scale in (1, 2):
            with self.subTest(scale=scale):
                frame = cv2.resize(
                    make_course(),
                    (320 * scale, 240 * scale),
                    interpolation=cv2.INTER_NEAREST,
                )
                detection = cones.detect_cones(frame, config)
                self.assertAlmostEqual(detection.normalized_x, 0.5, delta=0.005)
                self.assertAlmostEqual(detection.midpoint[0] / scale, 160, delta=1)
                self.assertEqual(detection.roi_box[0], 32 * scale)

    def test_shifted_corridor_is_not_split_at_image_center(self) -> None:
        detection = cones.detect_cones(make_course(shift=-60))
        self.assertEqual(tuple(cone.centroid.x for cone in detection.pair), (30, 170))
        self.assertAlmostEqual(detection.normalized_x, 100 / 319)

    def test_one_side_or_mismatched_depth_has_no_target(self) -> None:
        for items in (CONE_ROWS[::2], ((90, 190, 26, 20), (204, 156, 18, 12))):
            with self.subTest(items=items):
                frame = np.full((240, 320, 3), 255, dtype=np.uint8)
                for item in items:
                    draw_cone(frame, item[0], item[1], (item[2], item[3]))
                detection = cones.detect_cones(frame)
                self.assertIsNone(detection.pair)
                self.assertIsNone(detection.midpoint)
                self.assertIsNone(detection.normalized_x)

    def test_black_lines_blue_cones_and_downward_triangle_are_ignored(self) -> None:
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        frame[:, 80:90] = 0
        frame[:, 240:250] = 0
        draw_cone(frame, 160, 190, (30, 24), color=(255, 0, 0))
        cv2.fillPoly(
            frame,
            [np.array(((120, 100), (180, 100), (150, 145)), np.int32)],
            (0, 0, 255),
        )
        detection = cones.detect_cones(frame)
        self.assertEqual(detection.candidates, ())
        self.assertIsNone(detection.pair)

    def test_wrapper_uses_existing_motor_control_and_preserves_input(self) -> None:
        for shift in (-30, 30):
            with self.subTest(shift=shift):
                frame = make_course(shift)
                before = frame.copy()
                detection = lane_tracer.detect_cone_lane(frame)
                self.assertEqual(detection.target, "cones")
                self.assertEqual(
                    detection.candidate_count,
                    len(cones.detect_cones(frame).candidates),
                )
                left, right = lane_tracer.compute_motor_speeds(detection.error)
                # 右へずれれば左輪指令が増え、左へずれれば減る。
                neutral_left, _ = lane_tracer.compute_motor_speeds(0)
                self.assertEqual(left > neutral_left, shift > 0)
                self.assertGreaterEqual(min(left, right), 0)
                lane_tracer.draw_lane_detection(frame, detection)
                np.testing.assert_array_equal(frame, before)

    def test_invalid_config_is_rejected(self) -> None:
        for kwargs in (
            {"min_area": 0},
            {"roi": (0.5, 0, 0.4, 1)},
            {"lookahead_y": 2},
            {"min_pair_gap": 0.95},
            {"min_taper_ratio": 0.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                cones.ConeConfig(**kwargs)


class ConeTrackingTests(unittest.TestCase):
    def setUp(self) -> None:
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
        ):
            self.enterContext(patcher)

    def test_cones_drive_without_black_lines_and_stop_when_lost(self) -> None:
        self.cap.read.side_effect = [
            (True, make_course()),
            (True, np.full((240, 320, 3), 255, np.uint8)),
        ]
        self.gpio.input.side_effect = [1, 0]
        with redirect_stdout(io.StringIO()):
            lane_tracer.run_tracking(self.cap, track="cones")
        self.robot.left_motor.assert_called_once()
        self.robot.right_motor.assert_called_once()
        self.robot.stop.assert_called_once_with()

    def test_cones_do_not_trigger_triangle_stop_but_downward_sign_does(self) -> None:
        frame = make_course()
        signed = frame.copy()
        cv2.fillPoly(
            signed,
            [np.array(((125, 15), (195, 15), (160, 70)), np.int32)],
            (0, 0, 255),
        )
        self.cap.read.side_effect = [(True, frame), (True, signed), (True, frame)]
        self.gpio.input.side_effect = [1, 1, 0]
        with redirect_stdout(io.StringIO()):
            lane_tracer.run_tracking(
                self.cap,
                lane_tracer.DEFAULT_SIGN_CONFIG,
                track="cones",
            )
        self.robot.left_motor.assert_called_once()
        self.robot.right_motor.assert_called_once()
        self.assertEqual(self.robot.stop.call_count, 2)

    def test_cone_preview_does_not_initialize_robot(self) -> None:
        self.cap.read.return_value = (True, make_course())
        output = io.StringIO()
        with (
            patch.dict(sys.modules, {"RPi": None, "r3pi": None}),
            patch.object(lane_tracer, "show_lane_detection", return_value=True),
            redirect_stdout(output),
        ):
            lane_tracer.main(["--preview", "--track", "cones"])
        self.assertIn("cones=[", output.getvalue())
        self.assertEqual(self.robot.method_calls, [])
        self.cap.release.assert_called_once_with()

    def test_cli_passes_cone_options_to_tracking(self) -> None:
        with (
            patch.object(lane_tracer, "cap_sleep"),
            patch.object(lane_tracer, "run_tracking") as tracking,
            redirect_stdout(io.StringIO()),
        ):
            lane_tracer.main(
                [
                    "--track",
                    "cones",
                    "--cone-lookahead",
                    "0.65",
                    "--cone-roi",
                    "0.1",
                    "0.4",
                    "0.9",
                    "1",
                    "--cone-min-area",
                    "20",
                ],
            )
        self.assertEqual(tracking.call_args.kwargs["track"], "cones")
        config = tracking.call_args.kwargs["cone_config"]
        self.assertEqual(config.roi, (0.1, 0.4, 0.9, 1))
        self.assertEqual(config.lookahead_y, 0.65)
        self.assertEqual(config.min_area, 20)
        self.cap.release.assert_called_once_with()


class TriangleOrientationTests(unittest.TestCase):
    def test_downward_filter_excludes_upright_triangles(self) -> None:
        config = shapes.ShapeConfig(
            color="sign_red",
            kinds=("triangle",),
            triangle_orientation="down",
        )
        for points, expected in (
            (((80, 50), (120, 150), (40, 150)), False),
            (((40, 50), (120, 50), (80, 150)), True),
        ):
            with self.subTest(points=points):
                frame = np.full((240, 320, 3), 255, np.uint8)
                cv2.fillPoly(frame, [np.array(points, np.int32)], (0, 0, 255))
                self.assertEqual(shapes.detect_shapes(frame, config).detected, expected)
        self.assertEqual(
            replace(config, triangle_orientation="any").triangle_orientation,
            "any",
        )


if __name__ == "__main__":
    unittest.main()

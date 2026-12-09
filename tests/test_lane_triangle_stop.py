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
from example import lane_tracer


def make_frame(sign: str | None = None, hue: int = 155) -> np.ndarray:
    frame = np.full((240, 320, 3), 255, dtype=np.uint8)
    frame[:, 76:85] = 0
    frame[:, 236:245] = 0
    hsv = np.array([[[hue, 255, 255]]], dtype=np.uint8)
    color = tuple(int(value) for value in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
    if sign == "triangle":
        polygon = np.array(((125, 45), (195, 45), (160, 120)), dtype=np.int32)
        cv2.fillPoly(frame, [polygon], color)
    elif sign == "quadrilateral":
        cv2.rectangle(frame, (125, 45), (195, 120), color, -1)
    return frame


class TriangleStopTests(unittest.TestCase):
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
            patch.object(cv2, "imshow", side_effect=AssertionError("Unexpected GUI")),
            patch.object(cv2, "waitKey", side_effect=AssertionError("Unexpected GUI")),
        ):
            self.enterContext(patcher)

    def run_frames(
        self,
        frames: list[np.ndarray],
        config: lane_tracer.shapes.ShapeConfig | None = None,
        rois: tuple[tuple[float, float, float, float], ...] | None = None,
    ) -> str:
        self.cap.read.side_effect = [(True, frame) for frame in frames]
        self.gpio.input.side_effect = [1] * (len(frames) - 1) + [0]
        output = io.StringIO()
        with redirect_stdout(output):
            lane_tracer.run_tracking(self.cap, config, rois)
        return output.getvalue()

    def test_default_option_does_not_invoke_shape_detection(self) -> None:
        frames = [make_frame(), make_frame("triangle"), make_frame()]
        with patch.object(
            lane_tracer.shapes,
            "detect_shapes",
            side_effect=AssertionError("Sign option is disabled"),
        ):
            self.run_frames(frames)
        self.assertEqual(self.robot.left_motor.call_count, 3)
        self.assertEqual(self.robot.right_motor.call_count, 3)
        self.robot.stop.assert_not_called()

    def test_triangle_stops_and_keeps_stopped_after_sign_disappears(self) -> None:
        output = self.run_frames(
            [make_frame(), make_frame("triangle"), make_frame()],
            lane_tracer.DEFAULT_SIGN_CONFIG,
        )
        commands = [
            entry[0]
            for entry in self.robot.method_calls
            if entry[0] in {"left_motor", "right_motor", "stop"}
        ]
        self.assertEqual(commands, ["left_motor", "right_motor", "stop", "stop"])
        self.assertEqual(output.count("STOP: triangle sign recognized"), 2)

    def test_sign_detection_uses_full_image_independently_of_lane_roi(self) -> None:
        self.assertGreater(lane_tracer.DEFAULT_ROI[1] * 240, 120)
        self.run_frames([make_frame("triangle")], lane_tracer.DEFAULT_SIGN_CONFIG)
        self.robot.stop.assert_called_once_with()
        self.robot.left_motor.assert_not_called()
        self.robot.right_motor.assert_not_called()

    def test_quadrilateral_of_same_color_does_not_stop(self) -> None:
        self.run_frames([make_frame("quadrilateral")], lane_tracer.DEFAULT_SIGN_CONFIG)
        self.robot.stop.assert_not_called()
        self.robot.left_motor.assert_called_once()
        self.robot.right_motor.assert_called_once()

    def test_triangle_of_other_color_does_not_stop(self) -> None:
        self.run_frames(
            [make_frame("triangle", hue=120)],
            lane_tracer.DEFAULT_SIGN_CONFIG,
        )
        self.robot.stop.assert_not_called()
        self.robot.left_motor.assert_called_once()

    def test_sign_color_and_minimum_area_are_configurable(self) -> None:
        config = replace(lane_tracer.DEFAULT_SIGN_CONFIG, color="red")
        self.run_frames([make_frame("triangle", hue=0)], config)
        self.robot.stop.assert_called_once_with()
        self.robot.left_motor.assert_not_called()

    def test_default_option_stops_for_a_dark_red_outline_sign(self) -> None:
        frame = make_frame()
        polygon = np.array(((125, 45), (195, 45), (160, 120)), dtype=np.int32)
        cv2.polylines(frame, [polygon], isClosed=True, color=(30, 30, 130), thickness=6)
        self.run_frames([frame], lane_tracer.DEFAULT_SIGN_CONFIG)
        self.robot.stop.assert_called_once_with()
        self.robot.left_motor.assert_not_called()
        self.robot.right_motor.assert_not_called()

    def test_small_sign_does_not_stop(self) -> None:
        config = replace(lane_tracer.DEFAULT_SIGN_CONFIG, min_area=10000)
        self.run_frames([make_frame("triangle")], config)
        self.robot.stop.assert_not_called()
        self.robot.left_motor.assert_called_once()

    def test_sign_outside_explicit_detection_window_does_not_stop(self) -> None:
        self.run_frames(
            [make_frame("triangle")],
            lane_tracer.DEFAULT_SIGN_CONFIG,
            ((0.0, 0.7, 1.0, 1.0),),
        )
        self.robot.stop.assert_not_called()
        self.robot.left_motor.assert_called_once()

    def test_triangle_stop_has_priority_when_lane_is_missing(self) -> None:
        frame = make_frame("triangle")
        frame[:, :100] = 255
        frame[:, 220:] = 255
        output = self.run_frames([frame], lane_tracer.DEFAULT_SIGN_CONFIG)
        self.assertIn("STOP: triangle sign recognized", output)
        self.robot.stop.assert_called_once_with()
        self.robot.left_motor.assert_not_called()

    def test_main_passes_sign_configuration_to_tracking(self) -> None:
        with (
            patch.object(lane_tracer, "cap_sleep"),
            patch.object(lane_tracer, "run_tracking") as tracking,
            redirect_stdout(io.StringIO()),
        ):
            lane_tracer.main(
                [
                    "--stop-on-triangle",
                    "--sign-color",
                    "red",
                    "--sign-min-area",
                    "800",
                    "--sign-roi",
                    "0.1",
                    "0.1",
                    "0.9",
                    "0.6",
                ],
            )
        cap, config, rois = tracking.call_args.args
        self.assertIs(cap, self.cap)
        self.assertEqual(config.color, "red")
        self.assertEqual(config.kinds, ("triangle",))
        self.assertEqual(config.min_area, 800)
        self.assertEqual(rois, [[0.1, 0.1, 0.9, 0.6]])
        self.cap.release.assert_called_once_with()
        self.robot.stop.assert_called_once_with()

    def test_preview_with_sign_option_does_not_import_hardware(self) -> None:
        self.cap.read.return_value = (True, make_frame("triangle"))
        output = io.StringIO()
        with (
            patch.dict(sys.modules, {"RPi": None, "r3pi": None}),
            patch.object(lane_tracer, "show_lane_detection", return_value=True),
            redirect_stdout(output),
        ):
            lane_tracer.main(["--preview", "--stop-on-triangle"])
        self.assertIn("triangle", output.getvalue())
        self.assertIn("PREVIEW", output.getvalue())
        self.assertEqual(self.robot.method_calls, [])
        self.assertEqual(self.gpio.method_calls, [])
        self.cap.release.assert_called_once_with()

    def test_sign_detection_failure_stops_robot_and_releases_camera(self) -> None:
        self.cap.read.side_effect = [(True, make_frame()), (True, make_frame())]
        self.gpio.input.return_value = 1
        empty = lane_tracer.shapes.detect_shapes(
            make_frame(),
            lane_tracer.DEFAULT_SIGN_CONFIG,
        )
        with (
            patch.object(lane_tracer, "cap_sleep"),
            patch.object(
                lane_tracer.shapes,
                "detect_shapes",
                side_effect=[empty, RuntimeError("Detection failed")],
            ),
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "Detection failed"),
        ):
            lane_tracer.main(["--stop-on-triangle"])
        self.robot.left_motor.assert_called_once()
        self.assertEqual(self.robot.method_calls[-1][0], "stop")
        self.cap.release.assert_called_once_with()
        self.gpio.cleanup.assert_called_once_with()

    def test_invalid_minimum_area_is_rejected_before_initialization(self) -> None:
        with self.assertRaises(ValueError):
            lane_tracer.main(["--stop-on-triangle", "--sign-min-area", "-1"])
        self.assertEqual(self.robot.method_calls, [])
        self.assertEqual(self.gpio.method_calls, [])


if __name__ == "__main__":
    unittest.main()

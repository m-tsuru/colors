# 標準ライブラリのunittestを使用し、pytest専用の提案は適用しない。
# ruff: noqa: PT009, PT027
from __future__ import annotations

import io
import subprocess
import sys
import textwrap
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import colors
from example import carp_lovers


class ScriptImportTests(unittest.TestCase):
    def test_direct_script_import_without_pythonpath(self) -> None:
        script = Path(carp_lovers.__file__).resolve()
        code = textwrap.dedent("""\
            import importlib.util
            import runpy
            import sys
            from pathlib import Path

            script = Path(sys.argv[1])
            sys.path.insert(0, str(script.parent))
            namespace = runpy.run_path(str(script))
            expected_dir = script.parent.parent
            if Path(namespace["colors"].__file__) != expected_dir / "colors.py":
                raise AssertionError("Local colors module was not imported")
            spec = importlib.util.find_spec("r3pi")
            if spec is None or Path(spec.origin) != expected_dir / "r3pi.py":
                raise AssertionError("Local r3pi module is not discoverable")
            if "RPi" in sys.modules or "r3pi" in sys.modules:
                raise AssertionError("Importing the script initialized hardware")
            """)
        for script_name in ("carp_lovers.py", "lane_tracer.py"):
            with self.subTest(script=script_name):
                result = subprocess.run(  # noqa: S603
                    [
                        sys.executable,
                        "-I",
                        "-c",
                        code,
                        str(script.with_name(script_name)),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


class CentroidDirectionTests(unittest.TestCase):
    def test_thresholds_use_actual_image_width(self) -> None:
        for width in (160, 320, 640):
            for ratio, expected in (
                (0.0, "left"),
                (0.4, "left"),
                (0.401, "center"),
                (0.5, "center"),
                (0.599, "center"),
                (0.6, "right"),
                (0.999, "right"),
            ):
                with self.subTest(width=width, ratio=ratio):
                    self.assertEqual(
                        carp_lovers.get_centroid_direction(ratio * width, width),
                        expected,
                    )

    def test_invalid_coordinates_are_rejected(self) -> None:
        for cx, width in ((0, 0), (0, -1), (-1, 320), (320, 320), (float("nan"), 320)):
            with self.subTest(cx=cx, width=width), self.assertRaises(ValueError):
                carp_lovers.get_centroid_direction(cx, width)

    def test_zero_area_contour_is_ignored(self) -> None:
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[10, 5:15] = 255
        self.assertEqual(colors.find_blob_centroids(mask, min_area=0), ())


class TrackingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.robot = MagicMock()
        self.gpio = MagicMock()
        self.cap = MagicMock()
        rpi = MagicMock()
        rpi.GPIO = self.gpio
        patches = (
            patch.dict(sys.modules, {"r3pi": self.robot, "RPi": rpi}),
            patch.object(carp_lovers, "GUI", new=False),
            patch.object(carp_lovers.time, "sleep"),
            patch.object(colors, "open_camera", return_value=self.cap),
            # CUIではウォームアップ時もGUI APIを呼ばないことを確認する。
            patch.object(cv2, "imshow", side_effect=AssertionError("Unexpected GUI")),
            patch.object(cv2, "waitKey", side_effect=AssertionError("Unexpected GUI")),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_frame(self, frame: np.ndarray) -> None:
        self.cap.read.side_effect = [(True, frame)] * 31
        self.gpio.input.side_effect = [0, 1, 0]
        with redirect_stdout(io.StringIO()):
            carp_lovers.main()
        self.cap.release.assert_called_once_with()
        self.gpio.cleanup.assert_called_once_with()
        self.assertEqual(self.robot.method_calls[-1][0], "stop")

    def test_motor_commands_follow_centroid(self) -> None:
        for width, x, commands in (
            (320, 40, (("left_motor", -0.12), ("right_motor", 0.12))),
            (320, 160, (("forward", 0.15),)),
            (320, 280, (("left_motor", 0.12), ("right_motor", -0.12))),
            (640, 320, (("forward", 0.15),)),
        ):
            with self.subTest(width=width, x=x):
                self.robot.reset_mock()
                self.cap.reset_mock()
                self.gpio.reset_mock()
                frame = np.zeros((240, width, 3), dtype=np.uint8)
                cv2.rectangle(frame, (x - 15, 80), (x + 15, 160), (0, 0, 255), -1)
                self.run_frame(frame)
                for method, speed in commands:
                    getattr(self.robot, method).assert_called_once_with(speed)
                if commands[0][0] != "forward":
                    self.robot.forward.assert_not_called()

    def test_largest_blob_is_followed(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (250, 150), (270, 170), (0, 0, 255), -1)
        cv2.rectangle(frame, (20, 20), (100, 100), (0, 0, 255), -1)
        self.run_frame(frame)
        self.robot.left_motor.assert_called_once_with(-0.12)
        self.robot.right_motor.assert_called_once_with(0.12)

    def test_high_hue_red_is_detected(self) -> None:
        hsv = np.zeros((240, 320, 3), dtype=np.uint8)
        hsv[80:160, 140:180] = (175, 255, 255)
        self.run_frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.robot.forward.assert_called_once_with(0.15)

    def test_target_colors_can_be_changed(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[80:160, 140:180] = (255, 0, 0)
        with patch.object(carp_lovers, "TARGET_COLORS", ("red", "blue")):
            self.run_frame(frame)
        self.robot.forward.assert_called_once_with(0.15)

    def test_no_target_stops_without_moving(self) -> None:
        self.run_frame(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertEqual(self.robot.stop.call_count, 2)
        self.robot.forward.assert_not_called()
        self.robot.left_motor.assert_not_called()
        self.robot.right_motor.assert_not_called()

    def test_capture_failure_and_interrupt_stop_motors(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[80:160, 140:180] = (0, 0, 255)
        for failure in ((False, None), KeyboardInterrupt()):
            with self.subTest(failure=failure):
                self.robot.reset_mock()
                self.cap.reset_mock()
                self.gpio.reset_mock()
                self.cap.read.side_effect = [(True, frame)] * 31 + [failure]
                self.gpio.input.side_effect = [0, 1, 1]
                error = (
                    KeyboardInterrupt
                    if isinstance(failure, KeyboardInterrupt)
                    else RuntimeError
                )
                with redirect_stdout(io.StringIO()), self.assertRaises(error):
                    carp_lovers.main()
                self.robot.forward.assert_called_once_with(0.15)
                self.assertEqual(self.robot.method_calls[-1][0], "stop")
                self.cap.release.assert_called_once_with()
                self.gpio.cleanup.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()

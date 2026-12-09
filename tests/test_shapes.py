# 標準ライブラリのunittestを使用する。
# ruff: noqa: PT009, PT027
from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import colors
import shapes


def make_frame(color: tuple[int, int, int] = (0, 0, 255)) -> np.ndarray:
    frame = np.full((240, 320, 3), 255, dtype=np.uint8)
    triangle = np.array(((30, 180), (90, 40), (145, 180)), dtype=np.int32)
    cv2.fillPoly(frame, [triangle], color)
    cv2.rectangle(frame, (190, 80), (280, 190), color, -1)
    return frame


class ShapeDetectionTests(unittest.TestCase):
    def test_triangle_and_quadrilateral_with_exact_area_and_centroid(self) -> None:
        detection = shapes.detect_shapes(
            make_frame(),
            shapes.ShapeConfig(kernel_size=1, dilate_iterations=0),
        )
        self.assertTrue(detection.detected)
        self.assertEqual(
            tuple(shape.kind for shape in detection.shapes),
            ("quadrilateral", "triangle"),
        )
        rectangle = detection.shapes[0]
        self.assertEqual(rectangle.centroid.area, 9900)
        self.assertEqual((rectangle.centroid.x, rectangle.centroid.y), (235, 135))
        self.assertAlmostEqual(rectangle.area_ratio, 9900 / (320 * 240))
        self.assertEqual(
            tuple(shape.centroid.index for shape in detection.shapes),
            (0, 1),
        )

    def test_builtin_colors_and_red_hue_wraparound(self) -> None:
        for color_name, bgr in (
            ("blue", (255, 0, 0)),
            ("green", (0, 255, 0)),
            ("black", (0, 0, 0)),
        ):
            with self.subTest(color=color_name):
                result = shapes.detect_shapes(
                    make_frame(bgr),
                    shapes.ShapeConfig(color=color_name),
                )
                self.assertEqual(len(result.shapes), 2)
        hsv = cv2.cvtColor(make_frame(), cv2.COLOR_BGR2HSV)
        hsv[hsv[:, :, 1] > 0, 0] = 175
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.assertEqual(len(shapes.detect_shapes(frame).shapes), 2)

    def test_sign_red_and_arbitrary_custom_hsv(self) -> None:
        for color_name, hue, ranges in (
            ("sign_red", 155, None),
            ("yellow", 25, (shapes.HSVRange((20, 100, 100), (30, 255, 255)),)),
        ):
            with self.subTest(color=color_name):
                hsv = cv2.cvtColor(make_frame(), cv2.COLOR_BGR2HSV)
                hsv[hsv[:, :, 1] > 0, 0] = hue
                frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                config = shapes.ShapeConfig(color=color_name, hsv_ranges=ranges)
                self.assertEqual(len(shapes.detect_shapes(frame, config).shapes), 2)
                self.assertFalse(shapes.detect_shapes(frame).detected)

    def test_sign_red_includes_both_sides_of_hue_boundary(self) -> None:
        config = shapes.ShapeConfig(color="sign_red", kinds=("triangle",))
        for hue in (0, 5, 155, 175, 179):
            with self.subTest(hue=hue):
                frame = np.full((240, 320, 3), 220, dtype=np.uint8)
                hsv = np.array([[[hue, 180, 120]]], dtype=np.uint8)
                color = tuple(
                    int(value) for value in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
                )
                polygon = np.array(((70, 40), (250, 50), (160, 200)), dtype=np.int32)
                cv2.polylines(frame, [polygon], isClosed=True, color=color, thickness=7)
                cv2.putText(
                    frame,
                    "SLOW",
                    (110, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (80, 30, 20),
                    2,
                )
                detection = shapes.detect_shapes(frame, config)
                self.assertEqual(len(detection.shapes), 1)
                self.assertEqual(detection.shapes[0].kind, "triangle")

    def test_shape_and_area_filters(self) -> None:
        frame = make_frame()
        triangle_only = shapes.detect_shapes(
            frame,
            shapes.ShapeConfig(kinds=("triangle",)),
        )
        self.assertEqual(
            tuple(shape.kind for shape in triangle_only.shapes),
            ("triangle",),
        )
        for config in (
            shapes.ShapeConfig(min_area=20000),
            shapes.ShapeConfig(max_area_ratio=0.05),
        ):
            with self.subTest(config=config):
                self.assertFalse(shapes.detect_shapes(frame, config).detected)

    def test_red_outline_detects_entire_triangle_instead_of_one_side(self) -> None:
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        polygon = np.array(((60, 40), (260, 40), (160, 210)), dtype=np.int32)
        cv2.polylines(frame, [polygon], isClosed=True, color=(0, 0, 255), thickness=8)
        cv2.putText(
            frame,
            "SLOW",
            (110, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
        )
        detection = shapes.detect_shapes(frame, shapes.ShapeConfig(kinds=("triangle",)))
        self.assertEqual(len(detection.shapes), 1)
        self.assertEqual(len(detection.shapes[0].polygon), 3)
        self.assertGreater(
            detection.shapes[0].centroid.area,
            np.count_nonzero(detection.mask),
        )
        self.assertGreater(cv2.boundingRect(detection.shapes[0].polygon)[2], 190)

    def test_thin_side_and_thin_rectangle_are_rejected(self) -> None:
        for polygon in (
            ((30, 100), (250, 110), (245, 115)),
            ((30, 100), (250, 100), (250, 108), (30, 108)),
        ):
            with self.subTest(polygon=polygon):
                frame = np.full((240, 320, 3), 255, dtype=np.uint8)
                cv2.fillPoly(frame, [np.array(polygon, dtype=np.int32)], (0, 0, 255))
                self.assertFalse(shapes.detect_shapes(frame).detected)

    def test_small_rounded_triangle_is_not_misclassified_as_quadrilateral(self) -> None:
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        polygon = np.array(((125, 45), (195, 45), (160, 120)), dtype=np.int32)
        cv2.polylines(frame, [polygon], isClosed=True, color=(0, 0, 255), thickness=6)
        config = shapes.ShapeConfig()
        detection = shapes.detect_shapes(frame, config)
        contours, _ = cv2.findContours(
            detection.mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        contour = max(contours, key=cv2.contourArea)
        direct = cv2.approxPolyDP(
            contour,
            config.approximation_ratio * cv2.arcLength(contour, closed=True),
            closed=True,
        )
        self.assertEqual(len(direct), 4)
        self.assertEqual(tuple(shape.kind for shape in detection.shapes), ("triangle",))
        self.assertEqual(len(detection.shapes[0].polygon), 3)
        self.assertLess(
            abs(cv2.contourArea(detection.shapes[0].polygon) - cv2.contourArea(contour))
            / cv2.contourArea(contour),
            config.max_polygon_area_error,
        )

    def test_circle_pentagon_and_concave_polygon_are_rejected(self) -> None:
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        cv2.circle(frame, (80, 100), 40, (0, 0, 255), -1)
        cv2.fillPoly(
            frame,
            [
                np.array(
                    ((190, 60), (260, 60), (290, 110), (230, 160), (170, 110)),
                    dtype=np.int32,
                ),
            ],
            (0, 0, 255),
        )
        self.assertFalse(shapes.detect_shapes(frame).detected)
        frame[:] = 255
        cv2.fillPoly(
            frame,
            [np.array(((40, 40), (200, 120), (40, 200), (100, 120)), dtype=np.int32)],
            (0, 0, 255),
        )
        self.assertFalse(shapes.detect_shapes(frame).detected)

    def test_rotated_quadrilateral_and_trapezoid_are_supported(self) -> None:
        for polygon in (
            cv2.boxPoints(((160, 120), (100, 60), 30)).astype(np.int32),
            np.array(((100, 60), (220, 60), (260, 180), (60, 180)), dtype=np.int32),
        ):
            with self.subTest(polygon=polygon):
                frame = np.full((240, 320, 3), 255, dtype=np.uint8)
                cv2.fillPoly(frame, [polygon], (0, 0, 255))
                result = shapes.detect_shapes(frame)
                self.assertEqual(
                    tuple(shape.kind for shape in result.shapes),
                    ("quadrilateral",),
                )

    def test_multiple_rois_and_global_coordinates(self) -> None:
        frame = make_frame()
        result = shapes.detect_shapes(
            frame,
            rois=((0, 0, 0.5, 1), (0.5, 0.25, 0.95, 0.95)),
        )
        self.assertEqual(len(result.shapes), 2)
        rectangle = result.shapes[0]
        self.assertEqual(rectangle.roi_index, 1)
        self.assertAlmostEqual(rectangle.centroid.x, 235)
        self.assertAlmostEqual(rectangle.centroid.y, 135)
        self.assertGreater(np.min(rectangle.polygon[:, :, 0]), 180)
        self.assertEqual(result.mask.shape, frame.shape[:2])

    def test_overlapping_rois_do_not_duplicate_shapes(self) -> None:
        result = shapes.detect_shapes(make_frame(), rois=((0, 0, 1, 1), (0.5, 0, 1, 1)))
        self.assertEqual(len(result.shapes), 2)

    def test_clipped_shapes_are_rejected_unless_enabled(self) -> None:
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        cv2.rectangle(frame, (0, 50), (100, 150), (0, 0, 255), -1)
        self.assertFalse(shapes.detect_shapes(frame).detected)
        self.assertTrue(
            shapes.detect_shapes(
                frame,
                shapes.ShapeConfig(reject_border_touching=False),
            ).detected,
        )

    def test_extra_dilation_connects_fragmented_regions(self) -> None:
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:90, 30:36] = 255
        mask[20:90, 40:46] = 255
        config = shapes.ShapeConfig(dilate_iterations=0)
        separate = shapes.process_shape_mask(mask, config)
        connected = shapes.process_shape_mask(
            mask,
            replace(config, dilate_iterations=2),
        )
        self.assertEqual(cv2.connectedComponents(separate)[0], 3)
        self.assertEqual(cv2.connectedComponents(connected)[0], 2)

    def test_input_is_not_modified_and_saved_outputs_are_viewable(self) -> None:
        frame = make_frame()
        before = frame.copy()
        result = shapes.detect_shapes(frame)
        np.testing.assert_array_equal(frame, before)
        self.assertFalse(np.array_equal(result.result, frame))
        with tempfile.TemporaryDirectory() as directory:
            paths = shapes.save_shape_images(result, Path(directory))
            self.assertEqual(len(paths), 4)
            for path in paths:
                self.assertIsNotNone(cv2.imread(str(path)))

    def test_invalid_configuration_images_and_rois(self) -> None:
        for kwargs in (
            {"color": "unknown"},
            {"hsv_ranges": ()},
            {"min_area": 0},
            {"min_area": float("nan")},
            {"kernel_size": 2},
            {"dilate_iterations": -1},
            {"kinds": ("circle",)},
            {"max_area_ratio": 2},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                shapes.ShapeConfig(**kwargs)
        with self.assertRaises(ValueError):
            shapes.HSVRange((181, 0, 0), (180, 255, 255))
        for image in (
            np.zeros((10, 10), dtype=np.uint8),
            np.zeros((0, 10, 3), dtype=np.uint8),
            np.zeros((10, 10, 3), dtype=float),
        ):
            with self.subTest(image_shape=image.shape), self.assertRaises(ValueError):
                shapes.detect_shapes(image)
        for rois in ((), ((0.8, 0, 0.2, 1),), ((0, 0, 0.001, 1),)):
            with self.subTest(rois=rois), self.assertRaises(ValueError):
                shapes.detect_shapes(make_frame(), rois=rois)

    def test_shared_centroid_helper_ignores_zero_area_contour(self) -> None:
        contour = np.array((((10, 10),), ((20, 10),)), dtype=np.int32)
        self.assertIsNone(colors.compute_contour_centroid(contour, min_area=0))


class ShapeMotionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.detected = shapes.detect_shapes(make_frame())
        self.missing = shapes.detect_shapes(np.full((240, 320, 3), 255, dtype=np.uint8))

    def test_visible_mode_stops_after_shape_disappears(self) -> None:
        robot = MagicMock()
        trigger = shapes.ShapeTrigger()
        self.assertFalse(shapes.update_robot(self.missing, robot, trigger))
        self.assertTrue(shapes.update_robot(self.detected, robot, trigger, speed=0.15))
        self.assertFalse(shapes.update_robot(self.missing, robot, trigger))
        robot.forward.assert_called_once_with(0.15)
        self.assertEqual(robot.stop.call_count, 2)

    def test_latched_mode_moves_until_reset(self) -> None:
        trigger = shapes.ShapeTrigger(mode="latched")
        self.assertFalse(trigger.update(self.missing))
        self.assertTrue(trigger.update(self.detected))
        self.assertTrue(trigger.update(self.missing))
        trigger.reset()
        self.assertFalse(trigger.update(self.missing))

    def test_invalid_motion_config_does_not_drive(self) -> None:
        robot = MagicMock()
        for speed in (0, -1, 1.1, float("nan")):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                shapes.update_robot(self.detected, robot, shapes.ShapeTrigger(), speed)
        self.assertEqual(robot.method_calls, [])
        with self.assertRaises(ValueError):
            shapes.ShapeTrigger(mode="invalid")

    def test_live_capture_failure_or_interrupt_stops_robot(self) -> None:
        for failure in ((False, None), KeyboardInterrupt()):
            with self.subTest(failure=failure):
                robot = MagicMock()
                cap = MagicMock()
                cap.read.side_effect = [(True, make_frame()), failure]
                error = (
                    KeyboardInterrupt
                    if isinstance(failure, KeyboardInterrupt)
                    else RuntimeError
                )
                with (
                    patch.dict(sys.modules, {"r3pi": robot}),
                    patch.object(colors, "open_camera", return_value=cap),
                    patch.object(cv2, "imshow"),
                    patch.object(cv2, "waitKey", return_value=-1),
                    patch.object(cv2, "destroyAllWindows"),
                    redirect_stdout(io.StringIO()),
                    self.assertRaises(error),
                ):
                    shapes.run_camera(
                        shapes.parse_args(["--drive"]),
                        shapes.ShapeConfig(),
                    )
                robot.init.assert_called_once_with()
                robot.forward.assert_called_once_with(0.12)
                self.assertEqual(robot.method_calls[-1][0], "stop")
                cap.release.assert_called_once_with()


class ShapeCommandTests(unittest.TestCase):
    def test_offline_image_cli_runs_without_robot_and_saves_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            image = path / "input.png"
            self.assertTrue(cv2.imwrite(str(image), make_frame()))
            script = Path(shapes.__file__).resolve()
            result = subprocess.run(  # noqa: S603
                [
                    sys.executable,
                    str(script),
                    "--image",
                    str(image),
                    "--output-dir",
                    str(path / "output"),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("triangle", result.stdout)
            self.assertIn("quadrilateral", result.stdout)
            self.assertTrue((path / "output" / "shape_result.png").is_file())

    def test_incomplete_hsv_bounds_and_offline_driving_are_rejected(self) -> None:
        for argv in (
            ["--hsv-lower", "0", "0", "0"],
            ["--drive", "--once"],
            ["--drive", "--image", "test.png"],
        ):
            with (
                self.subTest(argv=argv),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                shapes.parse_args(argv)


if __name__ == "__main__":
    unittest.main()

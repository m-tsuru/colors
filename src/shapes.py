"""色付きの三角形・四角形の認識と、認識結果による走行制御。

    result = detect_shapes(frame, ShapeConfig(color="red", min_area=800))
    can_move = ShapeTrigger(mode="visible").update(result)

検出関数はカメラ・GPIO・モーターにアクセスしない。実機の前進はCLIの
--drive、またはupdate_robotを明示的に呼び出したときだけ行う。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

import cv2
import numpy as np

import colors

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    ImageU8 = NDArray[np.uint8]
    Contour = NDArray[np.int32]
    NormalizedROI = tuple[float, float, float, float]

SHAPE_VERTICES = {3: "triangle", 4: "quadrilateral"}
SHAPE_NAMES = tuple(SHAPE_VERTICES.values())
TRIGGER_MODES = ("visible", "latched")
TRIANGLE_ORIENTATIONS = ("any", "up", "down")
DEFAULT_SPEED = 0.12
MAX_APPROXIMATION_RATIO = 0.1
HSV_LIMITS = (180, 255, 255)
IMAGE_DIMENSIONS = 3
COLOR_CHANNELS = 3
CONTOUR_COLOR = (0, 255, 255)
POLYGON_COLOR = (0, 255, 0)


@dataclass(frozen=True, slots=True)
class HSVRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]

    def __post_init__(self) -> None:
        if len(self.lower) != len(HSV_LIMITS) or len(self.upper) != len(HSV_LIMITS):
            msg = "HSV bounds must each have three components"
            raise ValueError(msg)
        for lower, upper, limit in zip(
            self.lower,
            self.upper,
            HSV_LIMITS,
            strict=True,
        ):
            if not 0 <= lower <= upper <= limit:
                msg = f"Invalid HSV range: {self.lower}, {self.upper}"
                raise ValueError(msg)


# 標識の赤は色相0付近と、資料にある150〜179の両方を拾う。
# 一般的な赤の定義(red)はcolors.pyをそのまま使う。
EXTRA_COLOR_RANGES = {
    "black": (HSVRange((0, 0, 0), (180, 255, 70)),),
    "sign_red": (
        HSVRange((0, 50, 50), (10, 255, 255)),
        HSVRange((150, 50, 50), (179, 255, 255)),
    ),
}
AVAILABLE_COLORS = tuple(sorted({*colors.COLOR_RANGES, *EXTRA_COLOR_RANGES}))


@dataclass(frozen=True, slots=True)
class ShapeConfig:
    color: str = "red"
    kinds: tuple[str, ...] = SHAPE_NAMES
    hsv_ranges: tuple[HSVRange, ...] | None = None  # 指定時は色名の定義より優先する。
    min_area: float = 500.0  # 処理後の外側輪郭の面積(px²)。枠の内側も含む。
    max_area_ratio: float = 0.8  # 画像全体に対する最大面積の割合。
    approximation_ratio: float = 0.02  # 輪郭の周長に対する近似誤差。
    min_solidity: float = 0.9  # 輪郭面積 / 凸包面積。
    min_aspect_ratio: float = 0.15  # 回転外接矩形の短辺 / 長辺。細い断片を除外。
    max_polygon_area_error: float = 0.15
    kernel_size: int = 3
    dilate_iterations: int = 1  # 開閉処理後の追加膨張。0で無効。
    reject_border_touching: bool = True  # 検出窓で切れた図形を除外する。
    triangle_orientation: Literal["any", "up", "down"] = "any"

    def __post_init__(self) -> None:
        if self.hsv_ranges is not None:
            if not self.hsv_ranges:
                msg = "hsv_ranges must not be empty"
                raise ValueError(msg)
        elif self.color not in EXTRA_COLOR_RANGES:
            colors.validate_target_colors((self.color,))
        if not self.kinds or any(kind not in SHAPE_NAMES for kind in self.kinds):
            msg = f"kinds must contain one or more of {SHAPE_NAMES}"
            raise ValueError(msg)
        if self.triangle_orientation not in TRIANGLE_ORIENTATIONS:
            msg = f"triangle_orientation must be one of {TRIANGLE_ORIENTATIONS}"
            raise ValueError(msg)
        self._validate_geometry()
        if (
            self.kernel_size < 1
            or self.kernel_size % 2 == 0
            or self.dilate_iterations < 0
        ):
            msg = "kernel_size must be positive and odd; dilate_iterations must be >= 0"
            raise ValueError(msg)

    def _validate_geometry(self) -> None:
        if not self.min_area > 0:
            msg = "min_area must be positive"
            raise ValueError(msg)
        for name in ("max_area_ratio", "min_solidity", "min_aspect_ratio"):
            if not 0 < getattr(self, name) <= 1:
                msg = f"{name} must be within (0, 1]"
                raise ValueError(msg)
        if not 0 < self.approximation_ratio <= MAX_APPROXIMATION_RATIO:
            msg = "approximation_ratio must be within (0, 0.1]"
            raise ValueError(msg)
        if not 0 <= self.max_polygon_area_error < 1:
            msg = "max_polygon_area_error must be within [0, 1)"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class DetectedShape:
    kind: str
    color: str
    contour: Contour
    polygon: Contour
    centroid: colors.BlobCentroid
    area_ratio: float
    solidity: float
    aspect_ratio: float
    roi_index: int = 0


@dataclass(frozen=True, slots=True)
class ShapeDetectionResult:
    original: ImageU8
    raw_mask: ImageU8
    mask: ImageU8
    shapes: tuple[DetectedShape, ...]  # 面積降順。
    roi_boxes: tuple[tuple[int, int, int, int], ...]
    result: ImageU8

    @property
    def detected(self) -> bool:
        return bool(self.shapes)


def create_shape_mask(hsv: ImageU8, config: ShapeConfig) -> ImageU8:
    ranges = config.hsv_ranges
    if ranges is None:
        ranges = EXTRA_COLOR_RANGES.get(config.color)
    if ranges is None:
        return colors.create_color_mask(hsv, config.color)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for bounds in ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, bounds.lower, bounds.upper))
    return cast("ImageU8", mask)


def process_shape_mask(mask: ImageU8, config: ShapeConfig) -> ImageU8:
    opening = colors.MorphologyConfig(
        erode=True,
        dilate=True,
        kernel_size=config.kernel_size,
    )
    closing = replace(opening, order="dilate-erode")
    processed = colors.apply_morphology(mask, opening)
    processed = colors.apply_morphology(processed, closing)
    if config.dilate_iterations:
        dilation = colors.MorphologyConfig(
            dilate=True,
            kernel_size=config.kernel_size,
            iterations=config.dilate_iterations,
        )
        processed = colors.apply_morphology(processed, dilation)
    return processed


def approximate_shape_polygon(
    contour: Contour,
    area: float,
    config: ShapeConfig,
) -> Contour:
    """角の丸い三角形は、外接三角形との面積差で再評価する。"""
    perimeter = cv2.arcLength(contour, closed=True)
    polygon = cast(
        "Contour",
        cv2.approxPolyDP(contour, config.approximation_ratio * perimeter, closed=True),
    )
    if "triangle" not in config.kinds or SHAPE_VERTICES.get(len(polygon)) == "triangle":
        return polygon
    triangle_area, triangle = cv2.minEnclosingTriangle(contour)
    if (
        triangle is not None
        and abs(triangle_area - area) / area <= config.max_polygon_area_error
    ):
        return np.rint(triangle).astype(np.int32).reshape(-1, 1, 2)
    return polygon


def matches_triangle_orientation(
    polygon: Contour,
    orientation: Literal["any", "up", "down"],
) -> bool:
    if orientation == "any":
        return True
    ys = polygon.reshape(-1, 2)[:, 1]
    mid_y = (float(np.min(ys)) + float(np.max(ys))) / 2
    bottom_vertices = np.count_nonzero(ys > mid_y)
    return bottom_vertices == (1 if orientation == "down" else 2)


def classify_contour(
    contour: Contour,
    frame_area: int,
    config: ShapeConfig,
) -> DetectedShape | None:
    """凸な三角形・四角形を検証する。四角形には台形や回転した長方形も含む。"""
    centroid = colors.compute_contour_centroid(contour, config.min_area)
    if centroid is None or centroid.area > frame_area * config.max_area_ratio:
        return None
    polygon = approximate_shape_polygon(contour, centroid.area, config)
    kind = SHAPE_VERTICES.get(len(polygon))
    if kind not in config.kinds or not cv2.isContourConvex(polygon):
        return None
    if kind == "triangle" and not matches_triangle_orientation(
        polygon,
        config.triangle_orientation,
    ):
        return None
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = centroid.area / hull_area if hull_area > 0 else 0.0
    short_side, long_side = sorted(cv2.minAreaRect(contour)[1])
    aspect_ratio = short_side / long_side if long_side > 0 else 0.0
    area_error = abs(cv2.contourArea(polygon) - centroid.area) / centroid.area
    if (
        solidity < config.min_solidity
        or aspect_ratio < config.min_aspect_ratio
        or area_error > config.max_polygon_area_error
    ):
        return None
    return DetectedShape(
        kind,
        config.color,
        contour,
        polygon,
        centroid,
        centroid.area / frame_area,
        solidity,
        aspect_ratio,
    )


def compute_shape_rois(
    frame_shape: tuple[int, ...],
    rois: Sequence[NormalizedROI] | None,
) -> tuple[tuple[int, int, int, int], ...]:
    height, width = frame_shape[:2]
    windows = ((0.0, 0.0, 1.0, 1.0),) if rois is None else rois
    if not windows:
        msg = "At least one ROI must be specified"
        raise ValueError(msg)
    boxes = []
    for left, top, right, bottom in windows:
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            msg = "ROI must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1"
            raise ValueError(msg)
        box = (
            int(left * width),
            int(top * height),
            int(right * width),
            int(bottom * height),
        )
        if box[0] == box[2] or box[1] == box[3]:
            msg = "ROI is too small for the image"
            raise ValueError(msg)
        boxes.append(box)
    return tuple(boxes)


def find_shapes_in_roi(
    mask: ImageU8,
    box: tuple[int, int, int, int],
    roi_index: int,
    frame_area: int,
    config: ShapeConfig,
) -> list[DetectedShape]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x0, y0, x1, y1 = box
    offset = np.array([[[x0, y0]]], dtype=np.int32)
    shapes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if config.reject_border_touching and (
            x == 0 or y == 0 or x + width == x1 - x0 or y + height == y1 - y0
        ):
            continue
        shape = classify_contour(cast("Contour", contour), frame_area, config)
        if shape is None:
            continue
        blob = shape.centroid
        shapes.append(
            replace(
                shape,
                contour=shape.contour + offset,
                polygon=shape.polygon + offset,
                centroid=replace(blob, x=blob.x + x0, y=blob.y + y0),
                roi_index=roi_index,
            ),
        )
    return shapes


def draw_shapes(
    frame: ImageU8,
    shapes: Sequence[DetectedShape],
    roi_boxes: Sequence[tuple[int, int, int, int]] = (),
) -> ImageU8:
    annotated = frame.copy()
    for x0, y0, x1, y1 in roi_boxes:
        cv2.rectangle(annotated, (x0, y0), (x1 - 1, y1 - 1), (255, 150, 0), 1)
    for shape in shapes:
        cv2.drawContours(annotated, [shape.contour], -1, CONTOUR_COLOR, 1)
        cv2.polylines(
            annotated,
            [shape.polygon],
            isClosed=True,
            color=POLYGON_COLOR,
            thickness=2,
        )
        x, y, _, _ = cv2.boundingRect(shape.polygon)
        label = f"{shape.color} {shape.kind} A={shape.centroid.area:.0f} ({shape.area_ratio:.1%})"
        cv2.putText(
            annotated,
            label,
            (x, max(15, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            CONTOUR_COLOR,
            1,
        )
    return colors.draw_centroids(annotated, tuple(shape.centroid for shape in shapes))


def detect_shapes(
    frame: ImageU8,
    config: ShapeConfig | None = None,
    rois: Sequence[NormalizedROI] | None = None,
) -> ShapeDetectionResult:
    """BGR画像を検出する。roisは(左,上,右,下)の[0,1]座標で複数指定できる。"""
    if (
        frame.ndim != IMAGE_DIMENSIONS
        or frame.shape[2] != COLOR_CHANNELS
        or frame.size == 0
        or frame.dtype != np.uint8
    ):
        msg = "frame must be a nonempty uint8 BGR image"
        raise ValueError(msg)
    config = config if config is not None else ShapeConfig()
    boxes = compute_shape_rois(frame.shape, rois)
    raw_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mask = np.zeros_like(raw_mask)
    shapes: list[DetectedShape] = []
    seen = set()
    for index, box in enumerate(boxes):
        x0, y0, x1, y1 = box
        hsv = cast("ImageU8", cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV))
        raw = create_shape_mask(hsv, config)
        processed = process_shape_mask(raw, config)
        raw_mask[y0:y1, x0:x1] |= raw
        mask[y0:y1, x0:x1] |= processed
        for shape in find_shapes_in_roi(
            processed,
            box,
            index,
            frame.shape[0] * frame.shape[1],
            config,
        ):
            key = cv2.boundingRect(shape.contour), shape.kind
            if key not in seen:
                seen.add(key)
                shapes.append(shape)
    shapes.sort(key=lambda shape: shape.centroid.area, reverse=True)
    ordered = tuple(
        replace(shape, centroid=replace(shape.centroid, index=index))
        for index, shape in enumerate(shapes)
    )
    result = draw_shapes(frame, ordered, boxes)
    return ShapeDetectionResult(frame, raw_mask, mask, ordered, boxes, result)


@dataclass(slots=True)
class ShapeTrigger:
    """visible: 認識中だけ前進。latched: 一度認識したらresetまで前進を維持する。"""

    mode: Literal["visible", "latched"] = "visible"
    active: bool = False

    def __post_init__(self) -> None:
        if self.mode not in TRIGGER_MODES:
            msg = f"mode must be one of {TRIGGER_MODES}"
            raise ValueError(msg)

    def update(self, detection: ShapeDetectionResult) -> bool:
        self.active = detection.detected or (self.mode == "latched" and self.active)
        return self.active

    def reset(self) -> None:
        self.active = False


class RobotDriver(Protocol):
    def forward(self, speed: float) -> None: ...
    def stop(self) -> None: ...


def update_robot(
    detection: ShapeDetectionResult,
    robot: RobotDriver,
    trigger: ShapeTrigger,
    speed: float = DEFAULT_SPEED,
) -> bool:
    if not 0 < speed <= 1:
        msg = "speed must be within (0, 1]"
        raise ValueError(msg)
    active = trigger.update(detection)
    if active:
        robot.forward(speed)
    else:
        robot.stop()
    return active


def save_shape_images(detection: ShapeDetectionResult, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, image in (
        ("original", detection.original),
        ("raw_mask", detection.raw_mask),
        ("mask", detection.mask),
        ("result", detection.result),
    ):
        path = output_dir / f"shape_{name}.png"
        if not cv2.imwrite(str(path), image):
            msg = f"Failed to save image: {path}"
            raise OSError(msg)
        paths.append(path)
    return paths


def print_shapes(detection: ShapeDetectionResult) -> None:
    if not detection.detected:
        print("Shapes: none", flush=True)
    for shape in detection.shapes:
        print(
            f"[{shape.centroid.index}] {shape.color} {shape.kind} area={shape.centroid.area:.1f} ratio={shape.area_ratio:.3f} solidity={shape.solidity:.3f} aspect={shape.aspect_ratio:.3f} roi={shape.roi_index}",
            flush=True,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recognize colored triangles and quadrilaterals; optionally drive a robot.",
    )
    parser.add_argument(
        "--color",
        default="red",
        help=f"Color name ({', '.join(AVAILABLE_COLORS)}), or a custom name with HSV bounds",
    )
    parser.add_argument("--shapes", nargs="+", choices=SHAPE_NAMES, default=SHAPE_NAMES)
    parser.add_argument(
        "--min-area",
        type=float,
        default=500.0,
        help="Minimum outer contour area in pixels squared",
    )
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--dilate-iterations", type=int, default=1)
    parser.add_argument("--hsv-lower", nargs=3, type=int, metavar=("H", "S", "V"))
    parser.add_argument("--hsv-upper", nargs=3, type=int, metavar=("H", "S", "V"))
    parser.add_argument(
        "--roi",
        nargs=4,
        action="append",
        type=float,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Normalized detection window; can be repeated",
    )
    parser.add_argument("--image", type=Path)
    parser.add_argument(
        "--once",
        action="store_true",
        help="Capture one frame and save results without GUI",
    )
    parser.add_argument("--output-dir", type=Path, default=colors.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--camera", type=int, default=colors.CAMERA_INDEX)
    parser.add_argument("--width", type=int, default=colors.WIDTH)
    parser.add_argument("--height", type=int, default=colors.HEIGHT)
    parser.add_argument(
        "--drive",
        action="store_true",
        help="Enable robot control (camera streaming only)",
    )
    parser.add_argument("--mode", choices=TRIGGER_MODES, default="visible")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    args = parser.parse_args(argv)
    if (args.hsv_lower is None) != (args.hsv_upper is None):
        parser.error("--hsv-lower and --hsv-upper must be supplied together")
    if args.drive and (args.image is not None or args.once):
        parser.error("--drive requires camera streaming, without --image or --once")
    if not 0 < args.speed <= 1:
        parser.error("--speed must be within (0, 1]")
    return args


def run_interactive(
    cap: cv2.VideoCapture,
    args: argparse.Namespace,
    config: ShapeConfig,
    robot: RobotDriver | None = None,
) -> None:
    trigger = ShapeTrigger(args.mode)
    while True:
        ok, raw_frame = cap.read()
        if not ok or raw_frame is None:
            msg = "Failed to capture frame from camera"
            raise RuntimeError(msg)
        detection = detect_shapes(cast("ImageU8", raw_frame), config, args.roi)
        print_shapes(detection)
        if robot is not None:
            update_robot(detection, robot, trigger, args.speed)
        cv2.imshow("shape_mask", detection.mask)
        cv2.imshow("shapes", detection.result)
        key = cv2.waitKey(colors.WAIT_KEY_MS) & colors.KEY_MASK
        if key in colors.SAVE_KEYS:
            colors.print_saved_paths(save_shape_images(detection, args.output_dir))
        if key in colors.QUIT_KEYS:
            break


def run_camera(args: argparse.Namespace, config: ShapeConfig) -> None:
    robot = None
    cap = None
    try:
        if args.drive:
            import r3pi  # noqa: PLC0415

            robot = r3pi
            robot.init()
        cap = colors.open_camera(args.camera, args.width, args.height)
        if args.once:
            detection = detect_shapes(
                colors.capture_single_frame(cap),
                config,
                args.roi,
            )
            print_shapes(detection)
            colors.print_saved_paths(save_shape_images(detection, args.output_dir))
            return
        run_interactive(cap, args, config, robot)
    finally:
        try:
            if robot is not None:
                robot.stop()
        finally:
            if cap is not None:
                cap.release()
            if not args.once:
                cv2.destroyAllWindows()


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    hsv_ranges = None
    if args.hsv_lower is not None:
        hsv_ranges = (HSVRange(tuple(args.hsv_lower), tuple(args.hsv_upper)),)
    config = ShapeConfig(
        color=args.color,
        kinds=tuple(args.shapes),
        hsv_ranges=hsv_ranges,
        min_area=args.min_area,
        kernel_size=args.kernel_size,
        dilate_iterations=args.dilate_iterations,
    )
    if args.image is not None:
        detection = detect_shapes(colors.load_image(args.image), config, args.roi)
        print_shapes(detection)
        colors.print_saved_paths(save_shape_images(detection, args.output_dir))
    else:
        run_camera(args, config)


if __name__ == "__main__":
    main()

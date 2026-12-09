from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import cv2
import numpy as np

# ファイルを直接実行した場合も、src内の共通モジュールを読み込めるようにする。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import colors
import cones
import shapes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from shapes import NormalizedROI

    ImageU8 = NDArray[np.uint8]

GUI = True  # False: CUIで動作 (ssh利用の場合はこちら)。
WIDTH = colors.WIDTH
HEIGHT = colors.HEIGHT
START_SWITCH_PIN = 12
# 検出窓 (左端, 上端, 右端, 下端)。画像全体に対する比率で指定する。
DEFAULT_ROI = (0.0, 0.7, 1.0, 1.0)
BLACK_MAX_VALUE = 100  # HSVのV上限。床と黒線を分離できる値に調整する。
MORPH_KERNEL_RATIO = 0.01  # 実画像の短辺に対するカーネルサイズの比率。
MIN_LINE_AREA_RATIO = 0.002  # 検出窓の面積に対する最小輪郭面積の比率。
# 背景の大きな黒領域や横向きの影を、面積で順位付けする前に除外する。
MIN_LINE_HEIGHT_RATIO = 0.45  # 検出窓の高さの45%以上に伸びていること。
MAX_LINE_WIDTH_RATIO = 0.06  # 面積/高さで求めた平均幅が画像幅の6%以下。
MIN_LINE_ASPECT_RATIO = 3.0  # 高さ/平均幅が3以上の細長い領域を残す。
LINE_COUNT = 2
FORWARD_SPEED = 0.30
MAX_MOTOR_SPEED = 0.4
# 左右の駆動差の補正値。検出した2本が正しいことを確認してから調整する。
LEFT_MOTOR_SCALE = 1.0
RIGHT_MOTOR_SCALE = 0.85
STEERING_GAIN = 0.4
CENTER_X_NORMALIZED = 0.5
CENTER_TOLERANCE = 0.03  # 正規化座標で中央±3%は直進する。
ROI_COLOR_BGR = (0, 200, 0)
TARGET_COLOR_BGR = (0, 255, 255)
REFERENCE_COLOR_BGR = (255, 150, 0)
DEFAULT_SIGN_CONFIG = shapes.ShapeConfig(color="sign_red", kinds=("triangle",))
DEFAULT_CONE_CONFIG = cones.ConeConfig()


@dataclass(frozen=True, slots=True)
class LaneDetection:
    roi_box: tuple[int, int, int, int]
    mask: ImageU8
    centroids: tuple[colors.BlobCentroid, ...]  # 面積上位2領域を左から並べたもの。
    midpoint: tuple[float, float] | None  # ROI原点のずれを補正した画像全体の座標。
    normalized_x: float | None
    candidate_count: int
    target: str = "lines"
    overview: ImageU8 | None = None

    @property
    def error(self) -> float | None:
        return (
            None
            if self.normalized_x is None
            else self.normalized_x - CENTER_X_NORMALIZED
        )


def normalize_coordinate(value: float, minimum: float, maximum: float) -> float:
    """x_n = (x - x_min) / (x_max - x_min) で座標を[0, 1]に正規化する。"""
    if not minimum < maximum:
        msg = "minimum must be smaller than maximum"
        raise ValueError(msg)
    if not minimum <= value <= maximum:
        msg = "value must be within [minimum, maximum]"
        raise ValueError(msg)
    return (value - minimum) / (maximum - minimum)


def compute_roi_box(
    frame_shape: tuple[int, ...],
    roi: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    left, top, right, bottom = roi
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        msg = "ROI must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1"
        raise ValueError(msg)
    x0, y0, x1, y1 = (
        int(width * left),
        int(height * top),
        int(width * right),
        int(height * bottom),
    )
    if width <= 1 or x1 <= x0 or y1 <= y0:
        msg = "Image or ROI is too small"
        raise ValueError(msg)
    return x0, y0, x1, y1


def filter_line_mask(mask: ImageU8, frame_width: int) -> ImageU8:
    """黒い背景を除外し、縦方向に伸びる細い線の候補だけを残す。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    accepted = np.zeros_like(mask)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area <= 0:
            continue
        _, _, _, height = cv2.boundingRect(contour)
        mean_width = area / height
        if (
            height < mask.shape[0] * MIN_LINE_HEIGHT_RATIO
            or mean_width > frame_width * MAX_LINE_WIDTH_RATIO
            or height / mean_width < MIN_LINE_ASPECT_RATIO
        ):
            continue
        cv2.drawContours(accepted, [contour], -1, 255, cv2.FILLED)
    return cast("ImageU8", cv2.bitwise_and(mask, accepted))


def detect_lane(
    frame: ImageU8,
    roi: tuple[float, float, float, float] = DEFAULT_ROI,
) -> LaneDetection:
    """線らしい形状の領域に絞り、面積上位2本の重心と中点を求める。"""
    x0, y0, x1, y1 = compute_roi_box(frame.shape, roi)
    # 遠方で2本の線がつながっていても、窓内では別々の輪郭として検出する。
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    # 黒は色相・彩度にかかわらず明度Vが低い画素として抽出する。
    mask = cast("ImageU8", cv2.inRange(hsv, (0, 0, 0), (180, 255, BLACK_MAX_VALUE)))

    # 実画像サイズに追従し、奇数カーネルで重心の片寄りを避ける。
    kernel_size = max(1, round(min(frame.shape[:2]) * MORPH_KERNEL_RATIO)) | 1
    opening = colors.MorphologyConfig(erode=True, dilate=True, kernel_size=kernel_size)
    closing = colors.MorphologyConfig(
        erode=True,
        dilate=True,
        kernel_size=kernel_size,
        order="dilate-erode",
    )
    mask = colors.apply_morphology(mask, opening)
    mask = colors.apply_morphology(mask, closing)
    mask = filter_line_mask(mask, frame.shape[1])

    # 線の候補だけを面積降順に並べる。広い背景は順位付けの対象にしない。
    candidates = colors.find_blob_centroids(
        mask,
        min_area=mask.size * MIN_LINE_AREA_RATIO,
    )
    blobs = candidates[:LINE_COUNT]
    centroids = tuple(
        colors.BlobCentroid(index, blob.x + x0, blob.y + y0, blob.area)
        for index, blob in enumerate(sorted(blobs, key=lambda blob: blob.x))
    )
    midpoint = None
    normalized_x = None
    if len(centroids) == LINE_COUNT:
        left, right = centroids
        midpoint = ((left.x + right.x) / 2, (left.y + right.y) / 2)
        # 検出窓の座標ではなく画像全体の座標を、実際の幅で正規化する。
        normalized_x = normalize_coordinate(midpoint[0], 0.0, float(frame.shape[1] - 1))
    return LaneDetection(
        (x0, y0, x1, y1),
        mask,
        centroids,
        midpoint,
        normalized_x,
        len(candidates),
    )


def detect_cone_lane(
    frame: ImageU8,
    config: cones.ConeConfig | None = None,
) -> LaneDetection:
    detection = cones.detect_cones(frame, config)
    centroids = (
        tuple(cone.centroid for cone in detection.pair)
        if detection.pair is not None
        else ()
    )
    return LaneDetection(
        detection.roi_box,
        detection.mask,
        centroids,
        detection.midpoint,
        detection.normalized_x,
        len(detection.candidates),
        "cones",
        detection.result,
    )


def detect_route(
    frame: ImageU8,
    track: Literal["lines", "cones"],
    cone_config: cones.ConeConfig | None = None,
) -> LaneDetection:
    return (
        detect_cone_lane(frame, cone_config) if track == "cones" else detect_lane(frame)
    )


def sign_config_for_track(
    config: shapes.ShapeConfig | None,
    track: Literal["lines", "cones"],
) -> shapes.ShapeConfig | None:
    # 走路の上向きのコーンと、停止用の下向き標識を区別する。
    if config is not None and track == "cones":
        return replace(config, triangle_orientation="down")
    return config


def normalized_line_positions(
    detection: LaneDetection,
    width: int,
) -> tuple[float, ...]:
    return tuple(
        normalize_coordinate(blob.x, 0.0, float(width - 1))
        for blob in detection.centroids
    )


def format_lane_detection(detection: LaneDetection, width: int) -> str:
    positions = normalized_line_positions(detection, width)
    lines = ", ".join(
        f"{index}:x_n={position:.3f},area={blob.area:.1f}"
        for index, (position, blob) in enumerate(
            zip(positions, detection.centroids, strict=True),
        )
    )
    center = (
        "x_n=none error=none"
        if detection.normalized_x is None
        else f"x_n={detection.normalized_x:.3f} error={detection.error:+.3f}"
    )
    return (
        f"{center} candidates={detection.candidate_count} {detection.target}=[{lines}]"
    )


def compute_motor_speeds(error: float | None) -> tuple[float, float]:
    """ずれに比例した操舵に、左右の駆動差を補う直進補正を適用する。"""
    if error is None:
        return 0.0, 0.0
    if not -CENTER_X_NORMALIZED <= error <= 1 - CENTER_X_NORMALIZED:
        msg = "error must be within [-0.5, 0.5]"
        raise ValueError(msg)
    correction = 0.0 if abs(error) <= CENTER_TOLERANCE else STEERING_GAIN * error
    # 後退やその場旋回を避け、速度を制限しながら通路中央へ向きを修正する。
    left = max(
        0.0,
        min(MAX_MOTOR_SPEED, (FORWARD_SPEED + correction) * LEFT_MOTOR_SCALE),
    )
    right = max(
        0.0,
        min(MAX_MOTOR_SPEED, (FORWARD_SPEED - correction) * RIGHT_MOTOR_SCALE),
    )
    return left, right


def draw_lane_detection(
    frame: ImageU8,
    detection: LaneDetection,
    status: str = "",
) -> ImageU8:
    background = frame if detection.overview is None else detection.overview
    annotated = colors.draw_centroids(background.copy(), detection.centroids)
    x0, y0, x1, y1 = detection.roi_box
    cv2.rectangle(annotated, (x0, y0), (x1 - 1, y1 - 1), ROI_COLOR_BGR, 1)
    reference_x = round((frame.shape[1] - 1) * CENTER_X_NORMALIZED)
    cv2.line(
        annotated,
        (reference_x, y0),
        (reference_x, y1 - 1),
        REFERENCE_COLOR_BGR,
        1,
    )
    label = f"STOP: need two {detection.target}"
    if detection.midpoint is not None:
        left, right = detection.centroids
        midpoint = (round(detection.midpoint[0]), round(detection.midpoint[1]))
        cv2.line(
            annotated,
            (round(left.x), round(left.y)),
            (round(right.x), round(right.y)),
            TARGET_COLOR_BGR,
            1,
        )
        cv2.circle(annotated, midpoint, 5, TARGET_COLOR_BGR, -1)
        cv2.line(
            annotated,
            (reference_x, frame.shape[0] - 1),
            midpoint,
            TARGET_COLOR_BGR,
            2,
        )
        label = f"x_n={detection.normalized_x:.3f} error={detection.error:+.3f}"
    if status:
        label = f"{status} {label}"
    cv2.putText(
        annotated,
        label,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        TARGET_COLOR_BGR,
        1,
    )
    return annotated


def show_lane_detection(
    frame: ImageU8,
    detection: LaneDetection,
    status: str = "",
) -> bool:
    if not GUI:
        return False
    cv2.imshow("lane_mask", detection.mask)
    cv2.imshow("lane_tracer", draw_lane_detection(frame, detection, status))
    return cv2.waitKey(1) & colors.KEY_MASK in colors.QUIT_KEYS


def show_triangle_detection(detection: shapes.ShapeDetectionResult | None) -> None:
    if detection is None or not GUI:
        return
    cv2.imshow("triangle_mask", detection.mask)
    cv2.imshow("triangle_sign", detection.result)


def run_preview(
    sign_config: shapes.ShapeConfig | None = None,
    sign_rois: Sequence[NormalizedROI] | None = None,
    *,
    track: Literal["lines", "cones"] = "lines",
    cone_config: cones.ConeConfig | None = None,
) -> None:
    """GPIO・シリアル通信を開始せず、静止状態の検出を確認する。"""
    cap = colors.open_camera(colors.CAMERA_INDEX, WIDTH, HEIGHT)
    sign_config = sign_config_for_track(sign_config, track)
    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                msg = "Failed to capture frame from camera"
                raise RuntimeError(msg)
            frame = cast("ImageU8", raw_frame)
            detection = detect_route(frame, track, cone_config)
            sign_detection = None
            if sign_config is not None:
                sign_detection = shapes.detect_shapes(frame, sign_config, sign_rois)
                shapes.print_shapes(sign_detection)
            print(f"PREVIEW {format_lane_detection(detection, frame.shape[1])}")
            show_triangle_detection(sign_detection)
            if show_lane_detection(frame, detection, "PREVIEW"):
                break
    finally:
        cap.release()
        if GUI:
            cv2.destroyAllWindows()


def cap_sleep(cap: cv2.VideoCapture, n: int) -> None:
    for _ in range(n):
        ok, frame = cap.read()
        if not ok or frame is None:
            msg = "Failed to capture frame from camera"
            raise RuntimeError(msg)
        if GUI:
            cv2.imshow("lane_tracer", frame)
            cv2.waitKey(5)


def run_tracking(
    cap: cv2.VideoCapture,
    sign_config: shapes.ShapeConfig | None = None,
    sign_rois: Sequence[NormalizedROI] | None = None,
    *,
    track: Literal["lines", "cones"] = "lines",
    cone_config: cones.ConeConfig | None = None,
) -> None:
    from RPi import GPIO  # noqa: PLC0415

    import r3pi  # noqa: PLC0415

    # 三角標識による停止は、一度認識したら画面から消えても維持する。
    stop_trigger = shapes.ShapeTrigger(mode="latched")
    sign_config = sign_config_for_track(sign_config, track)
    while True:
        ok, raw_frame = cap.read()
        if not ok or raw_frame is None:
            msg = "Failed to capture frame from camera"
            raise RuntimeError(msg)

        frame = cast("ImageU8", raw_frame)
        detection = detect_route(frame, track, cone_config)
        sign_detection = None
        if sign_config is not None:
            sign_detection = shapes.detect_shapes(frame, sign_config, sign_rois)
        status = ""
        if sign_detection is not None and stop_trigger.update(sign_detection):
            r3pi.stop()
            status = "STOP: triangle sign recognized"
        elif detection.error is None:
            r3pi.stop()
            status = f"STOP: detected {len(detection.centroids)}/{LINE_COUNT} {detection.target}"
        else:
            left, right = compute_motor_speeds(detection.error)
            r3pi.left_motor(left)
            r3pi.right_motor(right)
            status = f"left={left:.3f} right={right:.3f}"
        print(f"{status} {format_lane_detection(detection, frame.shape[1])}")

        display_status = status if status.startswith("STOP:") else ""
        show_triangle_detection(sign_detection)
        if show_lane_detection(frame, detection, display_status):
            break
        if GPIO.input(START_SWITCH_PIN) == 0:
            r3pi.play("O4 T120 L16 ceg>crg>c8")
            break


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Follow a corridor marked by black lines or red cones.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Inspect detections without initializing GPIO or motors (q/Esc to quit)",
    )
    parser.add_argument(
        "--track",
        choices=("lines", "cones"),
        default="lines",
        help="Corridor boundaries to follow (default: lines)",
    )
    parser.add_argument(
        "--cone-roi",
        nargs=4,
        type=float,
        default=DEFAULT_CONE_CONFIG.roi,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Normalized cone detection window (default: 0 0.35 1 1)",
    )
    parser.add_argument(
        "--cone-lookahead",
        type=float,
        default=DEFAULT_CONE_CONFIG.lookahead_y,
        help="Image-height ratio at which to choose a cone pair (default: 0.75)",
    )
    parser.add_argument(
        "--cone-min-area",
        type=float,
        default=DEFAULT_CONE_CONFIG.min_area,
        help="Minimum cone contour area in pixels squared (default: 8)",
    )
    parser.add_argument(
        "--stop-on-triangle",
        action="store_true",
        help="Stop after recognizing a triangular sign (downward signs only in cone mode)",
    )
    parser.add_argument(
        "--sign-color",
        choices=shapes.AVAILABLE_COLORS,
        default=DEFAULT_SIGN_CONFIG.color,
        help="Sign color (default: sign_red, hue 0-10 and 150-179)",
    )
    parser.add_argument(
        "--sign-min-area",
        type=float,
        default=DEFAULT_SIGN_CONFIG.min_area,
        help="Minimum sign contour area in pixels squared (default: 500)",
    )
    parser.add_argument(
        "--sign-roi",
        nargs=4,
        action="append",
        type=float,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Normalized sign detection window; repeat for multiple windows (default: full image)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cone_config = None
    if args.track == "cones":
        cone_config = cones.ConeConfig(
            roi=tuple(args.cone_roi),
            lookahead_y=args.cone_lookahead,
            min_area=args.cone_min_area,
        )
    sign_config = None
    if args.stop_on_triangle:
        sign_config = shapes.ShapeConfig(
            color=args.sign_color,
            kinds=("triangle",),
            min_area=args.sign_min_area,
        )
    if args.preview:
        run_preview(
            sign_config,
            args.sign_roi,
            track=args.track,
            cone_config=cone_config,
        )
        return

    # インポートだけでGPIOやシリアル通信を開始しないよう、実行時に読み込む。
    from RPi import GPIO  # noqa: PLC0415

    import r3pi  # noqa: PLC0415

    cap = None
    try:
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(START_SWITCH_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        # print("Push GPIO 12 white switch to start !")
        # while GPIO.input(START_SWITCH_PIN) == 1:
        #     time.sleep(0.1)
        # while GPIO.input(START_SWITCH_PIN) == 0:
        #     time.sleep(0.1)
        # time.sleep(1.0)

        r3pi.init()
        r3pi.cls()
        r3pi.play("O5 T120 L16 ceg>crg>c8")
        time.sleep(1.0)

        cap = colors.open_camera(colors.CAMERA_INDEX, WIDTH, HEIGHT)
        cap_sleep(cap, 30)
        run_tracking(
            cap,
            sign_config,
            args.sign_roi,
            track=args.track,
            cone_config=cone_config,
        )
    finally:
        # 例外やCtrl+Cで終了した場合も、先にモーターを停止する。
        try:
            r3pi.stop()
        finally:
            if cap is not None:
                cap.release()
            if GUI:
                cv2.destroyAllWindows()
            GPIO.cleanup()

    print("Program terminated successfully")


if __name__ == "__main__":
    main()

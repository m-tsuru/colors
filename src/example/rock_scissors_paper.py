from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np

from main import (
    CAMERA_INDEX,
    COLOR_RANGES,
    DEFAULT_OUTPUT_DIR,
    HEIGHT,
    KEY_MASK,
    QUIT_KEYS,
    SAVE_KEYS,
    WAIT_KEY_MS,
    WIDTH,
    BlobCentroid,
    MorphologyConfig,
    apply_morphology,
    capture_single_frame,
    create_color_mask,
    draw_centroids,
    extract_contour_mask,
    find_blob_centroids,
    open_camera,
    overlay_red_contour,
    print_saved_paths,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    ImageU8 = NDArray[np.uint8]

# Mask / feature defaults
DEFAULT_MASK_MODE = "skin"
MASK_MODES = ("skin", "otsu", *sorted(COLOR_RANGES))
DEFAULT_MIN_HAND_AREA = 1500.0
DEFAULT_ROI_RATIO = 0.75
DEFAULT_MORPH_CONFIG = MorphologyConfig(
    erode=True,
    dilate=True,
    gradient=True,
    kernel_size=5,
    gradient_kernel_size=2,
    iterations=1,
    order="erode-dilate",
)

# Skin color range in YCrCb (more robust to illumination changes than HSV)
SKIN_YCRCB_LOWER: ImageU8 = np.array([0, 133, 77], dtype=np.uint8)
SKIN_YCRCB_UPPER: ImageU8 = np.array([255, 173, 127], dtype=np.uint8)
GAUSSIAN_BLUR_KERNEL = (5, 5)

# Defect / classification thresholds
MIN_CONTOUR_POINTS = 4
MIN_HULL_INDICES = 3
DEFECT_DEPTH_SCALE = 256.0
MAX_VALLEY_ANGLE_DEG = 85.0
MIN_VALLEY_DEPTH_RATIO = 0.25
PAPER_MIN_DEFECTS = 3
SCISSORS_DEFECT_COUNT = 2
PAPER_TWO_DEFECT_MAX_SOLIDITY = 0.70
PAPER_TWO_DEFECT_MAX_CIRCULARITY = 0.30
ROCK_MIN_SOLIDITY = 0.85
ROCK_MAX_RADIAL_RATIO = 1.65

# Drawing colors (BGR)
ROI_COLOR_BGR: tuple[int, int, int] = (0, 220, 0)
HULL_COLOR_BGR: tuple[int, int, int] = (255, 200, 0)
VALLEY_COLOR_BGR: tuple[int, int, int] = (255, 0, 255)
LABEL_BG_COLOR_BGR: tuple[int, int, int] = (0, 0, 0)
LABEL_TEXT_COLOR_BGR: tuple[int, int, int] = (255, 255, 255)
VALLEY_POINT_RADIUS = 3
LABEL_FONT_SCALE = 0.55
DETAIL_FONT_SCALE = 0.38
LABEL_OUTLINE_THICKNESS = 3
LABEL_TEXT_THICKNESS = 1
LABEL_ORIGIN = (8, 22)
DETAIL_ORIGIN = (8, 40)


class HandGesture(StrEnum):
    NONE = "NONE"
    ROCK = "ROCK"
    SCISSORS = "SCISSORS"
    PAPER = "PAPER"


@dataclass(frozen=True, slots=True)
class HandFeatures:
    centroid: BlobCentroid
    perimeter: float
    circularity: float
    solidity: float
    radial_ratio: float
    defect_count: int
    valley_points: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class RpsDetectionResult:
    original: ImageU8
    hand_mask: ImageU8
    gesture: HandGesture
    features: HandFeatures | None
    result: ImageU8


def compute_roi_box(
    frame_shape: tuple[int, ...],
    roi_ratio: float,
) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    box_size = max(1, round(min(height, width) * roi_ratio))
    x0 = (width - box_size) // 2
    y0 = (height - box_size) // 2
    return (x0, y0, x0 + box_size, y0 + box_size)


def create_hand_mask(
    frame: ImageU8,
    mask_mode: str,
    morphology: MorphologyConfig,
    roi_box: tuple[int, int, int, int] | None = None,
) -> ImageU8:
    blurred = cast("ImageU8", cv2.GaussianBlur(frame, GAUSSIAN_BLUR_KERNEL, 0))

    if mask_mode == "skin":
        ycrcb = cast("ImageU8", cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb))
        raw_mask = cast(
            "ImageU8",
            cv2.inRange(ycrcb, SKIN_YCRCB_LOWER, SKIN_YCRCB_UPPER),
        )
    elif mask_mode == "otsu":
        gray = cast("ImageU8", cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY))
        _, raw_mask_raw = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        raw_mask = cast("ImageU8", raw_mask_raw)
    elif mask_mode in COLOR_RANGES:
        hsv = cast("ImageU8", cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV))
        raw_mask = create_color_mask(hsv, mask_mode)
    else:
        msg = f"Unsupported mask mode: {mask_mode!r}"
        raise ValueError(msg)

    if roi_box is not None:
        x0, y0, x1, y1 = roi_box
        roi_only: ImageU8 = np.zeros_like(raw_mask)
        roi_only[y0:y1, x0:x1] = raw_mask[y0:y1, x0:x1]
        raw_mask = roi_only

    return apply_morphology(raw_mask, morphology)


def find_largest_contour(mask: ImageU8) -> NDArray[np.int32] | None:
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    return cast("NDArray[np.int32]", largest)


def count_finger_valleys(
    contour: NDArray[np.int32],
    area: float,
) -> tuple[tuple[int, int], ...]:
    if len(contour) < MIN_CONTOUR_POINTS or area <= 0:
        return ()

    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is None or len(hull_indices) < MIN_HULL_INDICES:
        return ()

    try:
        defects = cv2.convexityDefects(contour, hull_indices)
    except cv2.error:
        return ()

    if defects is None:
        return ()

    eq_radius = math.sqrt(area / math.pi)
    min_depth = eq_radius * MIN_VALLEY_DEPTH_RATIO
    contour_points = contour.reshape(-1, 2)
    valleys: list[tuple[int, int]] = []

    for defect in defects.reshape(-1, 4):
        start_idx, end_idx, far_idx, fixed_depth = (int(v) for v in defect)
        depth = fixed_depth / DEFECT_DEPTH_SCALE
        if depth < min_depth:
            continue

        start = contour_points[start_idx]
        end = contour_points[end_idx]
        far = contour_points[far_idx]

        side_a = float(np.linalg.norm(end - start))
        side_b = float(np.linalg.norm(far - start))
        side_c = float(np.linalg.norm(end - far))
        if side_b <= 0 or side_c <= 0:
            continue

        cos_angle = (side_b**2 + side_c**2 - side_a**2) / (2.0 * side_b * side_c)
        cos_angle = max(-1.0, min(1.0, cos_angle))
        angle_deg = math.degrees(math.acos(cos_angle))
        if angle_deg < MAX_VALLEY_ANGLE_DEG:
            valleys.append((int(far[0]), int(far[1])))

    return tuple(valleys)


def extract_hand_features(
    hand_mask: ImageU8,
    min_area: float = DEFAULT_MIN_HAND_AREA,
) -> tuple[HandFeatures, NDArray[np.int32]] | None:
    centroids = find_blob_centroids(hand_mask, min_area=min_area)
    if not centroids:
        return None

    centroid = centroids[0]
    contour = find_largest_contour(hand_mask)
    if contour is None:
        return None

    perimeter = float(cv2.arcLength(contour, closed=True))
    circularity = (
        (4.0 * math.pi * centroid.area) / (perimeter**2) if perimeter > 0 else 0.0
    )

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = centroid.area / hull_area if hull_area > 0 else 0.0

    points = contour.reshape(-1, 2).astype(np.float64)
    dx = points[:, 0] - centroid.x
    dy = points[:, 1] - centroid.y
    distances = np.hypot(dx, dy)
    mean_radius = float(np.mean(distances)) if len(distances) > 0 else 0.0
    radial_ratio = float(np.max(distances)) / mean_radius if mean_radius > 0 else 1.0

    valleys = count_finger_valleys(contour, centroid.area)
    features = HandFeatures(
        centroid=centroid,
        perimeter=perimeter,
        circularity=circularity,
        solidity=solidity,
        radial_ratio=radial_ratio,
        defect_count=len(valleys),
        valley_points=valleys,
    )
    return features, contour


def classify_hand_gesture(features: HandFeatures) -> HandGesture:
    if features.defect_count >= PAPER_MIN_DEFECTS:
        return HandGesture.PAPER
    if features.defect_count == SCISSORS_DEFECT_COUNT:
        if (
            features.solidity < PAPER_TWO_DEFECT_MAX_SOLIDITY
            and features.circularity < PAPER_TWO_DEFECT_MAX_CIRCULARITY
        ):
            return HandGesture.PAPER
        return HandGesture.SCISSORS
    if features.defect_count == 1:
        return HandGesture.SCISSORS
    if (
        features.solidity >= ROCK_MIN_SOLIDITY
        and features.radial_ratio <= ROCK_MAX_RADIAL_RATIO
    ):
        return HandGesture.ROCK
    return HandGesture.SCISSORS


def draw_outlined_text(
    image: ImageU8,
    text: str,
    origin: tuple[int, int],
    font_scale: float,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        LABEL_BG_COLOR_BGR,
        LABEL_OUTLINE_THICKNESS,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        LABEL_TEXT_COLOR_BGR,
        LABEL_TEXT_THICKNESS,
        cv2.LINE_AA,
    )


def detect_rps(
    frame: ImageU8,
    mask_mode: str = DEFAULT_MASK_MODE,
    morphology: MorphologyConfig | None = None,
    min_area: float = DEFAULT_MIN_HAND_AREA,
    roi_box: tuple[int, int, int, int] | None = None,
) -> RpsDetectionResult:
    morph_config = morphology if morphology is not None else DEFAULT_MORPH_CONFIG
    hand_mask = create_hand_mask(frame, mask_mode, morph_config, roi_box=roi_box)

    annotated = frame.copy()
    if roi_box is not None:
        x0, y0, x1, y1 = roi_box
        cv2.rectangle(annotated, (x0, y0), (x1, y1), ROI_COLOR_BGR, 1)

    extracted = extract_hand_features(hand_mask, min_area=min_area)
    if extracted is None:
        draw_outlined_text(annotated, "Gesture: NONE", LABEL_ORIGIN, LABEL_FONT_SCALE)
        return RpsDetectionResult(
            original=frame,
            hand_mask=hand_mask,
            gesture=HandGesture.NONE,
            features=None,
            result=annotated,
        )

    features, contour = extracted
    gesture = classify_hand_gesture(features)

    if morph_config.gradient:
        contour_mask = extract_contour_mask(hand_mask, morph_config)
        annotated = overlay_red_contour(annotated, contour_mask)

    hull = cv2.convexHull(contour)
    cv2.drawContours(annotated, [hull], -1, HULL_COLOR_BGR, 1)

    for vx, vy in features.valley_points:
        cv2.circle(annotated, (vx, vy), VALLEY_POINT_RADIUS, VALLEY_COLOR_BGR, -1)

    annotated = draw_centroids(annotated, (features.centroid,))
    draw_outlined_text(
        annotated,
        f"Gesture: {gesture.value}",
        LABEL_ORIGIN,
        LABEL_FONT_SCALE,
    )
    draw_outlined_text(
        annotated,
        (
            f"defects={features.defect_count} "
            f"sol={features.solidity:.2f} "
            f"circ={features.circularity:.2f}"
        ),
        DETAIL_ORIGIN,
        DETAIL_FONT_SCALE,
    )

    return RpsDetectionResult(
        original=frame,
        hand_mask=hand_mask,
        gesture=gesture,
        features=features,
        result=annotated,
    )


def save_rps_images(detection: RpsDetectionResult, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[tuple[str, ImageU8]] = [
        ("01_rps_original.png", detection.original),
        ("02_rps_hand_mask.png", detection.hand_mask),
        ("03_rps_result.png", detection.result),
    ]
    saved_paths: list[Path] = []
    for filename, image in outputs:
        path = output_dir / filename
        if not cv2.imwrite(str(path), image):
            msg = f"Failed to save image: {path}"
            raise OSError(msg)
        saved_paths.append(path)
    return saved_paths


def print_rps_result(detection: RpsDetectionResult) -> None:
    if detection.features is None:
        print("Gesture: NONE", flush=True)
        return

    feat = detection.features
    c = feat.centroid
    print(
        f"Gesture: {detection.gesture.value:<8s} "
        f"[{c.index}] centroid=({c.x:.1f}, {c.y:.1f}) "
        f"area={c.area:.1f} solidity={feat.solidity:.2f} "
        f"circ={feat.circularity:.2f} defects={feat.defect_count}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify Rock-Paper-Scissors hand gestures using OpenCV.",
    )
    parser.add_argument(
        "--mask-mode",
        choices=MASK_MODES,
        default=DEFAULT_MASK_MODE,
        help=f"Method to segment hand mask (default: {DEFAULT_MASK_MODE})",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=DEFAULT_MIN_HAND_AREA,
        help=f"Minimum hand blob area in pixels (default: {DEFAULT_MIN_HAND_AREA})",
    )
    parser.add_argument(
        "--roi",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict detection to a centered square ROI box (default: True)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save images (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=CAMERA_INDEX,
        help=f"Webcam device index (default: {CAMERA_INDEX})",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=WIDTH,
        help=f"Capture width (default: {WIDTH})",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=HEIGHT,
        help=f"Capture height (default: {HEIGHT})",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Capture one frame, classify gesture, save images, and exit",
    )
    return parser.parse_args()


def run_interactive(
    cap: cv2.VideoCapture,
    args: argparse.Namespace,
) -> None:
    print(
        f"RPS mode: mask={args.mask_mode}, roi={args.roi}, min_area={args.min_area}",
        flush=True,
    )
    print(
        "Place your hand inside the green box. Press 's' to save, 'q' / 'Esc' to quit.",
        flush=True,
    )

    latest_detection: RpsDetectionResult | None = None
    has_saved = False
    had_hand = False

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok:
                break

            frame = cast("ImageU8", raw_frame)
            roi_box = (
                compute_roi_box(frame.shape, DEFAULT_ROI_RATIO) if args.roi else None
            )
            detection = detect_rps(
                frame,
                mask_mode=args.mask_mode,
                min_area=args.min_area,
                roi_box=roi_box,
            )
            latest_detection = detection

            if detection.features is not None:
                print_rps_result(detection)
                had_hand = True
            elif had_hand:
                print_rps_result(detection)
                had_hand = False

            cv2.imshow("rps_mask", detection.hand_mask)
            cv2.imshow("rps_result", detection.result)

            key = cv2.waitKey(WAIT_KEY_MS) & KEY_MASK
            if key in SAVE_KEYS:
                saved_paths = save_rps_images(detection, args.output_dir)
                print_saved_paths(saved_paths)
                has_saved = True
            elif key in QUIT_KEYS:
                break
    finally:
        cv2.destroyAllWindows()

    if not has_saved and latest_detection is not None:
        saved_paths = save_rps_images(latest_detection, args.output_dir)
        print_saved_paths(saved_paths)


def main() -> None:
    args = parse_args()
    cap = open_camera(args.camera, args.width, args.height)
    try:
        if args.once:
            frame = capture_single_frame(cap)
            roi_box = (
                compute_roi_box(frame.shape, DEFAULT_ROI_RATIO) if args.roi else None
            )
            detection = detect_rps(
                frame,
                mask_mode=args.mask_mode,
                min_area=args.min_area,
                roi_box=roi_box,
            )
            print_rps_result(detection)
            saved_paths = save_rps_images(detection, args.output_dir)
            print_saved_paths(saved_paths)
        else:
            run_interactive(cap, args)
    finally:
        cap.release()


if __name__ == "__main__":
    main()

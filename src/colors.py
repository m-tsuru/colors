from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    ImageU8 = NDArray[np.uint8]

# Global parameters
WIDTH = 640 // 2  # Shrink the image capture size
HEIGHT = 480 // 2
CAMERA_INDEX = 0
DEFAULT_TARGET_COLORS: list[str] = ["blue", "red"]
DEFAULT_OUTPUT_DIR = Path("/tmp/pi")  # noqa: S108
DEFAULT_ENABLE_ERODE = False
DEFAULT_ENABLE_DILATE = False
DEFAULT_ENABLE_GRADIENT = False
DEFAULT_ENABLE_CENTROIDS = True
DEFAULT_MORPH_KERNEL_SIZE = 5
DEFAULT_GRADIENT_KERNEL_SIZE = 2
MIN_GRADIENT_KERNEL_SIZE = 2
DEFAULT_MORPH_ITERATIONS = 1
DEFAULT_MORPH_ORDER = "erode-dilate"
DEFAULT_MIN_BLOB_AREA = 50.0
MORPH_ORDERS = ("erode-dilate", "dilate-erode")
CONTOUR_COLOR_BGR: tuple[int, int, int] = (0, 0, 255)
CENTROID_POINT_COLOR_BGR: tuple[int, int, int] = (0, 255, 255)
CENTROID_OUTLINE_COLOR_BGR: tuple[int, int, int] = (0, 0, 0)
CENTROID_TEXT_COLOR_BGR: tuple[int, int, int] = (255, 255, 255)
CENTROID_POINT_RADIUS = 4
CENTROID_FONT_SCALE = 0.4
CENTROID_TEXT_OFFSET_X = 6
CENTROID_TEXT_OFFSET_Y = -6
CENTROID_TEXT_PADDING = 4
CENTROID_OUTLINE_THICKNESS = 3
CENTROID_TEXT_THICKNESS = 1
WARMUP_FRAMES = 10
WAIT_KEY_MS = 30
ESC_KEY = 27
SAVE_KEYS = frozenset({ord("s"), ord("S")})
QUIT_KEYS = frozenset({ESC_KEY, ord("q"), ord("Q")})
KEY_MASK = 0xFF

COLOR_RANGES: dict[str, tuple[tuple[ImageU8, ImageU8], ...]] = {
    "blue": (
        (
            np.array([110, 50, 50], dtype=np.uint8),
            np.array([130, 255, 255], dtype=np.uint8),
        ),
    ),
    "green": (
        (
            np.array([50, 50, 50], dtype=np.uint8),
            np.array([70, 255, 255], dtype=np.uint8),
        ),
    ),
    "red": (
        (
            np.array([0, 50, 50], dtype=np.uint8),
            np.array([10, 255, 255], dtype=np.uint8),
        ),
        (
            np.array([170, 50, 50], dtype=np.uint8),
            np.array([180, 255, 255], dtype=np.uint8),
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class MorphologyConfig:
    erode: bool = DEFAULT_ENABLE_ERODE
    dilate: bool = DEFAULT_ENABLE_DILATE
    gradient: bool = DEFAULT_ENABLE_GRADIENT
    kernel_size: int = DEFAULT_MORPH_KERNEL_SIZE
    gradient_kernel_size: int = DEFAULT_GRADIENT_KERNEL_SIZE
    iterations: int = DEFAULT_MORPH_ITERATIONS
    order: str = DEFAULT_MORPH_ORDER

    def __post_init__(self) -> None:
        if self.kernel_size < 1:
            msg = f"kernel_size must be >= 1, got: {self.kernel_size}"
            raise ValueError(msg)
        if self.gradient_kernel_size < MIN_GRADIENT_KERNEL_SIZE:
            msg = (
                f"gradient_kernel_size must be >= {MIN_GRADIENT_KERNEL_SIZE}, "
                f"got: {self.gradient_kernel_size}"
            )
            raise ValueError(msg)
        if self.iterations < 1:
            msg = f"iterations must be >= 1, got: {self.iterations}"
            raise ValueError(msg)
        if self.order not in MORPH_ORDERS:
            msg = f"order must be one of {MORPH_ORDERS}, got: {self.order!r}"
            raise ValueError(msg)

    @property
    def mask_ops_enabled(self) -> bool:
        return self.erode or self.dilate


@dataclass(frozen=True, slots=True)
class CentroidConfig:
    enabled: bool = DEFAULT_ENABLE_CENTROIDS
    min_area: float = DEFAULT_MIN_BLOB_AREA

    def __post_init__(self) -> None:
        if self.min_area < 0:
            msg = f"min_area must be >= 0, got: {self.min_area}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class BlobCentroid:
    index: int
    x: float
    y: float
    area: float


@dataclass(frozen=True, slots=True)
class DetectionResult:
    original: ImageU8
    hsv: ImageU8
    color_names: tuple[str, ...]
    color_masks: dict[str, ImageU8]
    raw_combined_mask: ImageU8
    combined_mask: ImageU8
    gradient_mask: ImageU8 | None
    color_objects: dict[str, ImageU8]
    centroids: tuple[BlobCentroid, ...]
    result: ImageU8
    morphology: MorphologyConfig


def validate_target_colors(target_colors: Sequence[str]) -> tuple[str, ...]:
    if not target_colors:
        msg = "At least one target color must be specified"
        raise ValueError(msg)

    seen: set[str] = set()
    validated: list[str] = []
    for color in target_colors:
        if color not in COLOR_RANGES:
            available = ", ".join(sorted(COLOR_RANGES))
            msg = f"Unsupported color: {color!r} (available: {available})"
            raise ValueError(msg)
        if color in seen:
            msg = f"Duplicate color specified: {color!r}"
            raise ValueError(msg)
        seen.add(color)
        validated.append(color)

    return tuple(validated)


def create_color_mask(hsv: ImageU8, color_name: str) -> ImageU8:
    ranges = COLOR_RANGES[color_name]
    mask: ImageU8 = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        range_mask = cast("ImageU8", cv2.inRange(hsv, lower, upper))
        mask = cast("ImageU8", cv2.bitwise_or(mask, range_mask))
    return mask


def apply_morphology(mask: ImageU8, config: MorphologyConfig) -> ImageU8:
    if not config.mask_ops_enabled:
        return mask

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (config.kernel_size, config.kernel_size),
    )
    processed = mask
    operations = (
        ("erode", "dilate") if config.order == "erode-dilate" else ("dilate", "erode")
    )
    for operation in operations:
        if operation == "erode" and config.erode:
            processed = cast(
                "ImageU8",
                cv2.erode(processed, kernel, iterations=config.iterations),
            )
        elif operation == "dilate" and config.dilate:
            processed = cast(
                "ImageU8",
                cv2.dilate(processed, kernel, iterations=config.iterations),
            )

    return processed


def extract_contour_mask(mask: ImageU8, config: MorphologyConfig) -> ImageU8:
    gradient_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (config.gradient_kernel_size, config.gradient_kernel_size),
    )
    return cast(
        "ImageU8",
        cv2.morphologyEx(
            mask,
            cv2.MORPH_GRADIENT,
            gradient_kernel,
            iterations=1,
        ),
    )


def overlay_red_contour(image: ImageU8, contour_mask: ImageU8) -> ImageU8:
    overlaid = image.copy()
    overlaid[contour_mask > 0] = CONTOUR_COLOR_BGR
    return overlaid


def compute_contour_centroid(
    contour: NDArray[np.int32],
    min_area: float = DEFAULT_MIN_BLOB_AREA,
) -> BlobCentroid | None:
    """面積ゼロ・微小輪郭を除外し、輪郭の重心を求める。"""
    moments = cv2.moments(contour)
    area = moments["m00"]
    if area <= 0 or area < min_area:
        return None
    return BlobCentroid(0, moments["m10"] / area, moments["m01"] / area, area)


def find_blob_centroids(
    mask: ImageU8,
    min_area: float = DEFAULT_MIN_BLOB_AREA,
) -> tuple[BlobCentroid, ...]:
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    raw_blobs: list[tuple[float, float, float]] = []
    for contour in contours:
        blob = compute_contour_centroid(cast("NDArray[np.int32]", contour), min_area)
        if blob is None:
            continue
        raw_blobs.append((blob.area, blob.x, blob.y))

    raw_blobs.sort(key=lambda item: item[0], reverse=True)
    return tuple(
        BlobCentroid(index=index, x=x_g, y=y_g, area=area)
        for index, (area, x_g, y_g) in enumerate(raw_blobs)
    )


def draw_centroids(
    image: ImageU8,
    centroids: Sequence[BlobCentroid],
) -> ImageU8:
    if not centroids:
        return image

    annotated = image.copy()
    height, width = annotated.shape[:2]

    for blob in centroids:
        cx = round(blob.x)
        cy = round(blob.y)
        cv2.circle(
            annotated,
            (cx, cy),
            CENTROID_POINT_RADIUS + 1,
            CENTROID_OUTLINE_COLOR_BGR,
            -1,
        )
        cv2.circle(
            annotated,
            (cx, cy),
            CENTROID_POINT_RADIUS,
            CENTROID_POINT_COLOR_BGR,
            -1,
        )

        label = f"[{blob.index}] ({blob.x:.1f}, {blob.y:.1f})"
        (text_w, text_h), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            CENTROID_FONT_SCALE,
            CENTROID_TEXT_THICKNESS,
        )
        text_x = max(
            CENTROID_TEXT_PADDING,
            min(cx + CENTROID_TEXT_OFFSET_X, width - text_w - CENTROID_TEXT_PADDING),
        )
        text_y = max(
            text_h + CENTROID_TEXT_PADDING,
            min(cy + CENTROID_TEXT_OFFSET_Y, height - CENTROID_TEXT_PADDING),
        )
        cv2.putText(
            annotated,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            CENTROID_FONT_SCALE,
            CENTROID_OUTLINE_COLOR_BGR,
            CENTROID_OUTLINE_THICKNESS,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            CENTROID_FONT_SCALE,
            CENTROID_TEXT_COLOR_BGR,
            CENTROID_TEXT_THICKNESS,
            cv2.LINE_AA,
        )

    return annotated


def detect_colors(
    frame: ImageU8,
    target_colors: Sequence[str],
    morphology: MorphologyConfig | None = None,
    centroid_config: CentroidConfig | None = None,
) -> DetectionResult:
    color_names = validate_target_colors(target_colors)
    morph_config = morphology if morphology is not None else MorphologyConfig()
    blob_config = centroid_config if centroid_config is not None else CentroidConfig()
    hsv = cast("ImageU8", cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))

    color_masks: dict[str, ImageU8] = {}
    color_objects: dict[str, ImageU8] = {}
    raw_combined_mask: ImageU8 = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for color_name in color_names:
        raw_mask = create_color_mask(hsv, color_name)
        raw_combined_mask = cast(
            "ImageU8",
            cv2.bitwise_or(raw_combined_mask, raw_mask),
        )
        mask = apply_morphology(raw_mask, morph_config)
        color_masks[color_name] = mask
        color_objects[color_name] = cast(
            "ImageU8",
            cv2.bitwise_and(frame, frame, mask=mask),
        )

    combined_mask = apply_morphology(raw_combined_mask, morph_config)
    if morph_config.gradient:
        gradient_mask: ImageU8 | None = extract_contour_mask(
            combined_mask,
            morph_config,
        )
        result = overlay_red_contour(frame, gradient_mask)
    else:
        gradient_mask = None
        result = cast(
            "ImageU8",
            cv2.bitwise_and(frame, frame, mask=combined_mask),
        )

    centroids = (
        find_blob_centroids(combined_mask, min_area=blob_config.min_area)
        if blob_config.enabled
        else ()
    )
    if centroids:
        result = draw_centroids(result, centroids)

    return DetectionResult(
        original=frame,
        hsv=hsv,
        color_names=color_names,
        color_masks=color_masks,
        raw_combined_mask=raw_combined_mask,
        combined_mask=combined_mask,
        gradient_mask=gradient_mask,
        color_objects=color_objects,
        centroids=centroids,
        result=result,
        morphology=morph_config,
    )


def save_images(detection: DetectionResult, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    named_images: list[tuple[str, ImageU8]] = [
        ("original", detection.original),
        ("hsv", detection.hsv),
        *(
            (f"mask_{color_name}", detection.color_masks[color_name])
            for color_name in detection.color_names
        ),
    ]
    if detection.morphology.mask_ops_enabled:
        named_images.append(("mask_combined_raw", detection.raw_combined_mask))
    named_images.append(("mask_combined", detection.combined_mask))
    if detection.gradient_mask is not None:
        named_images.append(("mask_gradient", detection.gradient_mask))
    named_images.extend(
        [
            *(
                (f"object_{color_name}", detection.color_objects[color_name])
                for color_name in detection.color_names
            ),
            ("result", detection.result),
        ],
    )

    saved_paths: list[Path] = []
    for index, (label, image) in enumerate(named_images, start=1):
        path = output_dir / f"{index:02d}_{label}.png"
        if not cv2.imwrite(str(path), image):
            msg = f"Failed to save image: {path}"
            raise OSError(msg)
        saved_paths.append(path)

    return saved_paths


def print_saved_paths(saved_paths: list[Path]) -> None:
    print("Saved images:", flush=True)
    for path in saved_paths:
        print(f"  - {path}", flush=True)


def print_centroids(centroids: Sequence[BlobCentroid]) -> None:
    if not centroids:
        print("Detected blobs: none", flush=True)
        return
    for blob in centroids:
        print(
            f"[{blob.index}] centroid=({blob.x:.1f}, {blob.y:.1f}) area={blob.area:.1f}",
            flush=True,
        )


def open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        msg = f"Failed to open camera {camera_index}"
        raise RuntimeError(msg)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def load_image(image_path: Path) -> ImageU8:
    if not image_path.is_file():
        msg = f"Image file not found: {image_path}"
        raise FileNotFoundError(msg)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        msg = f"Failed to load image: {image_path}"
        raise RuntimeError(msg)

    return cast("ImageU8", image)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_colors = " ".join(DEFAULT_TARGET_COLORS)
    parser = argparse.ArgumentParser(
        description="Detect one or more colors with OpenCV and save intermediate and result images.",
    )
    parser.add_argument(
        "--colors",
        nargs="+",
        choices=sorted(COLOR_RANGES),
        default=list(DEFAULT_TARGET_COLORS),
        metavar="COLOR",
        help=f"One or more color names to detect (default: {default_colors})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save intermediate and result images (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to an input image file (uses webcam if omitted)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=CAMERA_INDEX,
        help="Webcam device index (default: 0)",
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
        "--erode",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_ERODE,
        help=f"Enable morphological erosion on mask images (default: {DEFAULT_ENABLE_ERODE})",
    )
    parser.add_argument(
        "--dilate",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_DILATE,
        help=f"Enable morphological dilation on mask images (default: {DEFAULT_ENABLE_DILATE})",
    )
    parser.add_argument(
        "--gradient",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_GRADIENT,
        help=(
            "Enable mask contour extraction with cv2.morphologyEx(MORPH_GRADIENT) "
            f"(default: {DEFAULT_ENABLE_GRADIENT})"
        ),
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=DEFAULT_MORPH_KERNEL_SIZE,
        help=f"Kernel size for erosion/dilation (default: {DEFAULT_MORPH_KERNEL_SIZE})",
    )
    parser.add_argument(
        "--gradient-kernel-size",
        type=int,
        default=DEFAULT_GRADIENT_KERNEL_SIZE,
        help=(
            "Kernel size for contour extraction with MORPH_GRADIENT "
            f"(default: {DEFAULT_GRADIENT_KERNEL_SIZE})"
        ),
    )
    parser.add_argument(
        "--morph-iterations",
        type=int,
        default=DEFAULT_MORPH_ITERATIONS,
        help=f"Iterations for erosion/dilation (default: {DEFAULT_MORPH_ITERATIONS})",
    )
    parser.add_argument(
        "--morph-order",
        choices=MORPH_ORDERS,
        default=DEFAULT_MORPH_ORDER,
        help=f"Order when both --erode and --dilate are enabled (default: {DEFAULT_MORPH_ORDER})",
    )
    parser.add_argument(
        "--centroids",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_CENTROIDS,
        help=f"Enable blob centroid detection and overlay (default: {DEFAULT_ENABLE_CENTROIDS})",
    )
    parser.add_argument(
        "--min-blob-area",
        type=float,
        default=DEFAULT_MIN_BLOB_AREA,
        help=f"Minimum blob area in pixels for centroid calculation (default: {DEFAULT_MIN_BLOB_AREA})",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process one frame (from webcam or input image), save images to output-dir, and exit without GUI",
    )
    return parser.parse_args(argv)


def capture_single_frame(cap: cv2.VideoCapture) -> ImageU8:
    frame: ImageU8 | None = None
    for _ in range(WARMUP_FRAMES):
        ok, raw_frame = cap.read()
        if ok:
            frame = cast("ImageU8", raw_frame)

    if frame is None:
        msg = "Failed to capture frame from camera"
        raise RuntimeError(msg)

    return frame


def print_detection_config(
    color_names: tuple[str, ...],
    morphology: MorphologyConfig,
    centroid_config: CentroidConfig,
) -> None:
    print(f"Detecting colors: {', '.join(color_names)}", flush=True)
    print(
        f"Morphology: erode={morphology.erode}, dilate={morphology.dilate}, "
        f"gradient={morphology.gradient}, "
        f"kernel={morphology.kernel_size}x{morphology.kernel_size}, "
        f"gradient_kernel={morphology.gradient_kernel_size}x{morphology.gradient_kernel_size}, "
        f"iterations={morphology.iterations}, order={morphology.order}",
        flush=True,
    )
    print(
        f"Centroids: enabled={centroid_config.enabled}, min_area={centroid_config.min_area}",
        flush=True,
    )


def run_once(
    frame: ImageU8,
    target_colors: Sequence[str],
    output_dir: Path,
    morphology: MorphologyConfig,
    centroid_config: CentroidConfig,
) -> None:
    detection = detect_colors(
        frame,
        target_colors,
        morphology=morphology,
        centroid_config=centroid_config,
    )
    if centroid_config.enabled:
        print_centroids(detection.centroids)
    saved_paths = save_images(detection, output_dir)
    print_saved_paths(saved_paths)


def run_interactive_image(
    frame: ImageU8,
    target_colors: Sequence[str],
    output_dir: Path,
    morphology: MorphologyConfig,
    centroid_config: CentroidConfig,
) -> None:
    color_names = validate_target_colors(target_colors)
    mask_window = f"mask ({' + '.join(color_names)})"
    print_detection_config(color_names, morphology, centroid_config)
    print(
        "Press 's' to save images, or 'q' / 'Esc' to quit (auto-saves if not yet saved).",
        flush=True,
    )

    detection = detect_colors(
        frame,
        color_names,
        morphology=morphology,
        centroid_config=centroid_config,
    )
    if centroid_config.enabled:
        print_centroids(detection.centroids)

    has_saved = False
    try:
        cv2.imshow("frame", detection.original)
        cv2.imshow(mask_window, detection.combined_mask)
        cv2.imshow("result", detection.result)

        while True:
            key = cv2.waitKey(WAIT_KEY_MS) & KEY_MASK
            if key in SAVE_KEYS:
                saved_paths = save_images(detection, output_dir)
                print_saved_paths(saved_paths)
                has_saved = True
            elif key in QUIT_KEYS:
                break
    finally:
        cv2.destroyAllWindows()

    if not has_saved:
        saved_paths = save_images(detection, output_dir)
        print_saved_paths(saved_paths)


def run_interactive(
    cap: cv2.VideoCapture,
    target_colors: Sequence[str],
    output_dir: Path,
    morphology: MorphologyConfig,
    centroid_config: CentroidConfig,
) -> None:
    color_names = validate_target_colors(target_colors)
    mask_window = f"mask ({' + '.join(color_names)})"
    print_detection_config(color_names, morphology, centroid_config)
    print(
        "Press 's' to save images, or 'q' / 'Esc' to quit (auto-saves if not yet saved).",
        flush=True,
    )

    latest_detection: DetectionResult | None = None
    has_saved = False
    had_blobs = False

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok:
                break

            frame = cast("ImageU8", raw_frame)
            detection = detect_colors(
                frame,
                color_names,
                morphology=morphology,
                centroid_config=centroid_config,
            )
            latest_detection = detection

            if centroid_config.enabled:
                if detection.centroids:
                    print_centroids(detection.centroids)
                    had_blobs = True
                elif had_blobs:
                    print_centroids(detection.centroids)
                    had_blobs = False

            cv2.imshow("frame", detection.original)
            cv2.imshow(mask_window, detection.combined_mask)
            cv2.imshow("result", detection.result)

            key = cv2.waitKey(WAIT_KEY_MS) & KEY_MASK
            if key in SAVE_KEYS:
                saved_paths = save_images(detection, output_dir)
                print_saved_paths(saved_paths)
                has_saved = True
            elif key in QUIT_KEYS:
                break
    finally:
        cv2.destroyAllWindows()

    if not has_saved and latest_detection is not None:
        saved_paths = save_images(latest_detection, output_dir)
        print_saved_paths(saved_paths)


def main() -> None:
    args = parse_args()
    target_colors = validate_target_colors(args.colors)
    morphology = MorphologyConfig(
        erode=args.erode,
        dilate=args.dilate,
        gradient=args.gradient,
        kernel_size=args.kernel_size,
        gradient_kernel_size=args.gradient_kernel_size,
        iterations=args.morph_iterations,
        order=args.morph_order,
    )
    centroid_config = CentroidConfig(
        enabled=args.centroids,
        min_area=args.min_blob_area,
    )

    if args.image is not None:
        frame = load_image(args.image)
        if args.once:
            run_once(
                frame,
                target_colors,
                args.output_dir,
                morphology,
                centroid_config,
            )
        else:
            run_interactive_image(
                frame,
                target_colors,
                args.output_dir,
                morphology,
                centroid_config,
            )
        return

    cap = open_camera(args.camera, args.width, args.height)
    try:
        if args.once:
            frame = capture_single_frame(cap)
            run_once(
                frame,
                target_colors,
                args.output_dir,
                morphology,
                centroid_config,
            )
        else:
            run_interactive(
                cap,
                target_colors,
                args.output_dir,
                morphology,
                centroid_config,
            )
    finally:
        cap.release()


if __name__ == "__main__":
    main()

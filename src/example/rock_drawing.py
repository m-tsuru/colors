from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np

from main import (
    CAMERA_INDEX,
    DEFAULT_OUTPUT_DIR,
    HEIGHT,
    KEY_MASK,
    QUIT_KEYS,
    SAVE_KEYS,
    WAIT_KEY_MS,
    WIDTH,
    open_camera,
    print_saved_paths,
)
from rock_scissors_paper import (
    DEFAULT_MASK_MODE,
    DEFAULT_MIN_HAND_AREA,
    DEFAULT_ROI_RATIO,
    MASK_MODES,
    HandGesture,
    RpsDetectionResult,
    compute_roi_box,
    detect_rps,
    draw_outlined_text,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    ImageU8 = NDArray[np.uint8]

DEFAULT_PEN_COLOR_NAME = "yellow"
DEFAULT_PEN_THICKNESS = 4
DEFAULT_CLEAR_FRAMES = 1
CLEAR_KEYS = frozenset({ord("c"), ord("C")})

PEN_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "yellow": (0, 255, 255),
    "cyan": (255, 255, 0),
    "green": (0, 255, 0),
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "white": (255, 255, 255),
}

STATUS_ORIGIN = (8, 58)
STATUS_FONT_SCALE = 0.42
MIN_CLEAR_FRAMES = 1
MIN_PEN_THICKNESS = 1


@dataclass(frozen=True, slots=True)
class DrawingStepResult:
    detection: RpsDetectionResult
    canvas: ImageU8
    composed: ImageU8
    status: str
    drew: bool
    cleared: bool


@dataclass(slots=True)
class RockDrawingBoard:
    height: int
    width: int
    pen_color: tuple[int, int, int] = PEN_COLORS_BGR[DEFAULT_PEN_COLOR_NAME]
    pen_thickness: int = DEFAULT_PEN_THICKNESS
    clear_frames: int = DEFAULT_CLEAR_FRAMES
    canvas: ImageU8 = field(init=False)
    previous_point: tuple[int, int] | None = field(default=None, init=False)
    paper_streak: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.height < 1 or self.width < 1:
            msg = f"Invalid canvas size: {self.width}x{self.height}"
            raise ValueError(msg)
        if self.pen_thickness < MIN_PEN_THICKNESS:
            msg = f"pen_thickness must be >= {MIN_PEN_THICKNESS}, got: {self.pen_thickness}"
            raise ValueError(msg)
        if self.clear_frames < MIN_CLEAR_FRAMES:
            msg = (
                f"clear_frames must be >= {MIN_CLEAR_FRAMES}, got: {self.clear_frames}"
            )
            raise ValueError(msg)
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def clear(self) -> None:
        self.canvas.fill(0)
        self.previous_point = None
        self.paper_streak = 0

    def update(self, detection: RpsDetectionResult) -> DrawingStepResult:
        drew = False
        cleared = False

        if detection.gesture == HandGesture.ROCK and detection.features is not None:
            self.paper_streak = 0
            centroid = detection.features.centroid
            point = (round(centroid.x), round(centroid.y))
            if self.previous_point is None:
                radius = max(1, self.pen_thickness // 2)
                cv2.circle(self.canvas, point, radius, self.pen_color, -1, cv2.LINE_AA)
            else:
                cv2.line(
                    self.canvas,
                    self.previous_point,
                    point,
                    self.pen_color,
                    self.pen_thickness,
                    cv2.LINE_AA,
                )
            self.previous_point = point
            drew = True
            status = f"DRAWING ({point[0]}, {point[1]})"
        elif detection.gesture == HandGesture.PAPER:
            self.previous_point = None
            self.paper_streak += 1
            if self.paper_streak >= self.clear_frames:
                self.canvas.fill(0)
                cleared = True
                status = "CLEARED (PAPER)"
            else:
                status = f"CLEARING ({self.paper_streak}/{self.clear_frames})"
        else:
            self.previous_point = None
            self.paper_streak = 0
            status = f"PEN UP ({detection.gesture.value})"

        composed = overlay_canvas(detection.result, self.canvas)
        draw_outlined_text(
            composed,
            f"Mode: {status}",
            STATUS_ORIGIN,
            STATUS_FONT_SCALE,
        )

        return DrawingStepResult(
            detection=detection,
            canvas=self.canvas,
            composed=composed,
            status=status,
            drew=drew,
            cleared=cleared,
        )


def overlay_canvas(base_image: ImageU8, canvas: ImageU8) -> ImageU8:
    composed = base_image.copy()
    stroke_mask = np.any(canvas > 0, axis=2)
    composed[stroke_mask] = canvas[stroke_mask]
    return composed


def save_drawing_images(
    step: DrawingStepResult,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[tuple[str, ImageU8]] = [
        ("01_drawing_original.png", step.detection.original),
        ("02_drawing_mask.png", step.detection.hand_mask),
        ("03_drawing_canvas.png", step.canvas),
        ("04_drawing_result.png", step.composed),
    ]
    saved_paths: list[Path] = []
    for filename, image in outputs:
        path = output_dir / filename
        if not cv2.imwrite(str(path), image):
            msg = f"Failed to save image: {path}"
            raise OSError(msg)
        saved_paths.append(path)
    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Air-drawing with Rock-Paper-Scissors gestures: "
            "ROCK draws from fist centroid, PAPER clears the canvas."
        ),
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
        help="Restrict hand detection to a centered square ROI box (default: True)",
    )
    parser.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Flip webcam horizontally like a mirror for natural drawing (default: True)",
    )
    parser.add_argument(
        "--pen-color",
        choices=sorted(PEN_COLORS_BGR),
        default=DEFAULT_PEN_COLOR_NAME,
        help=f"Stroke color (default: {DEFAULT_PEN_COLOR_NAME})",
    )
    parser.add_argument(
        "--pen-thickness",
        type=int,
        default=DEFAULT_PEN_THICKNESS,
        help=f"Stroke line thickness in pixels (default: {DEFAULT_PEN_THICKNESS})",
    )
    parser.add_argument(
        "--clear-frames",
        type=int,
        default=DEFAULT_CLEAR_FRAMES,
        help=f"Consecutive PAPER frames required to clear strokes (default: {DEFAULT_CLEAR_FRAMES})",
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
    return parser.parse_args()


def run_interactive(
    cap: cv2.VideoCapture,
    args: argparse.Namespace,
) -> None:
    pen_color = PEN_COLORS_BGR[args.pen_color]
    print(
        f"Rock Drawing: mask={args.mask_mode}, roi={args.roi}, mirror={args.mirror}, "
        f"pen={args.pen_color} ({args.pen_thickness}px), clear_frames={args.clear_frames}",
        flush=True,
    )
    print(
        "ROCK: draw from fist centroid | PAPER: clear canvas | "
        "Other: pen up | 's': save, 'c': clear, 'q'/'Esc': quit",
        flush=True,
    )

    board: RockDrawingBoard | None = None
    latest_step: DrawingStepResult | None = None
    has_saved = False
    last_status = ""

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok:
                break

            frame = cast("ImageU8", raw_frame)
            if args.mirror:
                frame = cast("ImageU8", cv2.flip(frame, 1))

            if board is None:
                frame_h, frame_w = frame.shape[:2]
                board = RockDrawingBoard(
                    height=frame_h,
                    width=frame_w,
                    pen_color=pen_color,
                    pen_thickness=args.pen_thickness,
                    clear_frames=args.clear_frames,
                )

            roi_box = (
                compute_roi_box(frame.shape, DEFAULT_ROI_RATIO) if args.roi else None
            )
            detection = detect_rps(
                frame,
                mask_mode=args.mask_mode,
                min_area=args.min_area,
                roi_box=roi_box,
            )
            step = board.update(detection)
            latest_step = step

            if step.drew or step.cleared or step.status != last_status:
                print(f"Status: {step.status}", flush=True)
                last_status = step.status

            cv2.imshow("rock_mask", detection.hand_mask)
            cv2.imshow("rock_canvas", step.canvas)
            cv2.imshow("rock_drawing", step.composed)

            key = cv2.waitKey(WAIT_KEY_MS) & KEY_MASK
            if key in SAVE_KEYS:
                saved_paths = save_drawing_images(step, args.output_dir)
                print_saved_paths(saved_paths)
                has_saved = True
            elif key in CLEAR_KEYS:
                board.clear()
                print("Status: CLEARED (KEY)", flush=True)
            elif key in QUIT_KEYS:
                break
    finally:
        cv2.destroyAllWindows()

    if not has_saved and latest_step is not None:
        saved_paths = save_drawing_images(latest_step, args.output_dir)
        print_saved_paths(saved_paths)


def main() -> None:
    args = parse_args()
    cap = open_camera(args.camera, args.width, args.height)
    try:
        run_interactive(cap, args)
    finally:
        cap.release()


if __name__ == "__main__":
    main()

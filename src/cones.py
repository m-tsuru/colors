"""赤いコーン列から通路の中央を求める、ハードウェアに依存しない検出処理。"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import combinations
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np

import colors
import shapes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from shapes import Contour, ImageU8, NormalizedROI


@dataclass(frozen=True, slots=True)
class ConeConfig:
    roi: NormalizedROI = (0.0, 0.35, 1.0, 1.0)
    color: str = "sign_red"
    min_area: float = 8.0
    min_area_ratio: float = 0.00015
    max_area_ratio: float = 0.04
    min_height_ratio: float = 0.025
    max_height_ratio: float = 0.30
    min_aspect_ratio: float = 0.65  # 高さ/幅。底面の広いコーンも許容する。
    max_aspect_ratio: float = 3.0
    min_taper_ratio: float = 1.25  # 下側の平均幅/上側の平均幅。
    min_centroid_height: float = 0.52  # 重心が輪郭の上端からどれだけ下にあるか。
    max_circularity: float = 0.85
    min_solidity: float = 0.65
    lookahead_y: float = 0.75  # 画像全体で追従する前方位置。
    max_pair_y_difference: float = 0.08
    min_pair_gap: float = 0.18
    max_pair_gap: float = 0.90
    min_pair_size_ratio: float = 0.5

    def __post_init__(self) -> None:
        shapes.ShapeConfig(color=self.color, min_area=self.min_area)
        shapes.compute_shape_rois((100, 100, 3), (self.roi,))
        if not self.roi[1] <= self.lookahead_y <= self.roi[3]:
            msg = "lookahead_y must be within the vertical ROI range"
            raise ValueError(msg)
        for name in (
            "min_area_ratio",
            "max_area_ratio",
            "min_height_ratio",
            "max_height_ratio",
            "min_centroid_height",
            "max_circularity",
            "min_solidity",
            "max_pair_y_difference",
            "min_pair_gap",
            "max_pair_gap",
            "min_pair_size_ratio",
        ):
            if not 0 < getattr(self, name) <= 1:
                msg = f"{name} must be within (0, 1]"
                raise ValueError(msg)
        if not (
            self.min_area_ratio < self.max_area_ratio
            and self.min_height_ratio < self.max_height_ratio
            and self.min_pair_gap < self.max_pair_gap
        ):
            msg = "Minimum size and gap ratios must be smaller than their maxima"
            raise ValueError(msg)
        if not (
            0 < self.min_aspect_ratio < self.max_aspect_ratio
            and self.min_taper_ratio > 1
        ):
            msg = "Aspect ratio limits must be positive and ordered; min_taper_ratio must be > 1"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Cone:
    centroid: colors.BlobCentroid
    contour: Contour
    bounding_box: tuple[int, int, int, int]
    base_y: float
    taper_ratio: float
    circularity: float


@dataclass(frozen=True, slots=True)
class ConeDetection:
    roi_box: tuple[int, int, int, int]
    mask: ImageU8
    candidates: tuple[Cone, ...]
    pair: tuple[Cone, Cone] | None
    midpoint: tuple[float, float] | None
    normalized_x: float | None
    result: ImageU8


def classify_cone(
    contour: Contour,
    frame_shape: tuple[int, ...],
    config: ConeConfig,
) -> Cone | None:
    height, width = frame_shape[:2]
    frame_area = height * width
    blob = colors.compute_contour_centroid(
        contour,
        max(config.min_area, frame_area * config.min_area_ratio),
    )
    if blob is None or blob.area > frame_area * config.max_area_ratio:
        return None
    x, y, box_width, box_height = cv2.boundingRect(contour)
    aspect = box_height / box_width
    if not (
        height * config.min_height_ratio
        <= box_height
        <= height * config.max_height_ratio
        and config.min_aspect_ratio <= aspect <= config.max_aspect_ratio
    ):
        return None
    perimeter = cv2.arcLength(contour, closed=True)
    circularity = 4 * math.pi * blob.area / perimeter**2
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if (
        circularity > config.max_circularity
        or blob.area / hull_area < config.min_solidity
    ):
        return None

    # 塗りつぶした外形で上下の幅を比較し、球や下向きの標識を除外する。
    silhouette = np.zeros((box_height, box_width), dtype=np.uint8)
    local = contour - np.array([[[x, y]]], dtype=np.int32)
    cv2.drawContours(silhouette, [local], -1, 255, cv2.FILLED)
    widths = np.count_nonzero(silhouette, axis=1)
    upper_width = float(
        np.mean(widths[int(box_height * 0.15) : max(1, int(box_height * 0.45))]),
    )
    lower_width = float(
        np.mean(widths[int(box_height * 0.55) : max(1, int(box_height * 0.85))]),
    )
    taper = lower_width / max(upper_width, 1.0)
    centroid_height = (blob.y - y) / max(box_height - 1, 1)
    if taper < config.min_taper_ratio or centroid_height < config.min_centroid_height:
        return None
    return Cone(
        blob,
        contour,
        (x, y, box_width, box_height),
        float(y + box_height - 1),
        taper,
        circularity,
    )


def select_cone_pair(
    candidates: Sequence[Cone],
    frame_shape: tuple[int, ...],
    config: ConeConfig,
) -> tuple[Cone, Cone] | None:
    """同じ奥行きにある左右の組から、注視位置に近い組を選ぶ。"""
    height, width = frame_shape[:2]
    best = None
    best_score = float("inf")
    for first, second in combinations(candidates, 2):
        left, right = sorted((first, second), key=lambda cone: cone.centroid.x)
        gap = (right.centroid.x - left.centroid.x) / (width - 1)
        y_difference = abs(left.base_y - right.base_y) / (height - 1)
        sizes = left.bounding_box[3], right.bounding_box[3]
        if not (
            config.min_pair_gap <= gap <= config.max_pair_gap
            and y_difference <= config.max_pair_y_difference
            and min(sizes) / max(sizes) >= config.min_pair_size_ratio
        ):
            continue
        mean_y = (left.base_y + right.base_y) / 2 / (height - 1)
        score = abs(mean_y - config.lookahead_y) + y_difference
        if score < best_score:
            best = left, right
            best_score = score
    return best


def draw_cones(
    frame: ImageU8,
    candidates: Sequence[Cone],
    pair: tuple[Cone, Cone] | None,
    config: ConeConfig,
) -> ImageU8:
    result = frame.copy()
    for cone in candidates:
        selected = pair is not None and any(cone is item for item in pair)
        cv2.drawContours(
            result,
            [cone.contour],
            -1,
            (0, 255, 255) if selected else (0, 200, 0),
            2,
        )
    y = round((frame.shape[0] - 1) * config.lookahead_y)
    cv2.line(result, (0, y), (frame.shape[1] - 1, y), (255, 150, 0), 1)
    return result


def detect_cones(frame: ImageU8, config: ConeConfig | None = None) -> ConeDetection:
    config = config if config is not None else ConeConfig()
    if frame.shape[0] <= 1 or frame.shape[1] <= 1:
        msg = "Image width and height must be greater than 1"
        raise ValueError(msg)
    box = shapes.compute_shape_rois(frame.shape, (config.roi,))[0]
    x0, y0, x1, y1 = box
    color_config = shapes.ShapeConfig(color=config.color)
    hsv = cast("ImageU8", cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV))
    mask = shapes.create_shape_mask(hsv, color_config)
    kernel_size = max(1, round(min(frame.shape[:2]) * 0.01)) | 1
    opening = colors.MorphologyConfig(erode=True, dilate=True, kernel_size=kernel_size)
    mask = colors.apply_morphology(mask, opening)
    mask = colors.apply_morphology(mask, replace(opening, order="dilate-erode"))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    accepted = np.zeros_like(mask)
    candidates = []
    offset = np.array([[[x0, y0]]], dtype=np.int32)
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        # 画面端・窓の端で切れたコーンは、対応する列を決める材料にしない。
        if x == 0 or y == 0 or x + box_width == x1 - x0 or y + box_height == y1 - y0:
            continue
        cone = classify_cone(cast("Contour", contour), frame.shape, config)
        if cone is None:
            continue
        cv2.drawContours(accepted, [contour], -1, 255, cv2.FILLED)
        candidates.append(
            replace(
                cone,
                contour=cone.contour + offset,
                centroid=replace(
                    cone.centroid,
                    x=cone.centroid.x + x0,
                    y=cone.centroid.y + y0,
                ),
                bounding_box=(x + x0, y + y0, box_width, box_height),
                base_y=cone.base_y + y0,
            ),
        )
    candidates.sort(key=lambda cone: cone.base_y, reverse=True)
    ordered = tuple(
        replace(cone, centroid=replace(cone.centroid, index=index))
        for index, cone in enumerate(candidates)
    )
    pair = select_cone_pair(ordered, frame.shape, config)
    midpoint = None
    normalized_x = None
    if pair is not None:
        left, right = pair
        midpoint = (
            (left.centroid.x + right.centroid.x) / 2,
            (left.centroid.y + right.centroid.y) / 2,
        )
        normalized_x = midpoint[0] / (frame.shape[1] - 1)
    result = draw_cones(frame, ordered, pair, config)
    return ConeDetection(
        box,
        cast("ImageU8", cv2.bitwise_and(mask, accepted)),
        ordered,
        pair,
        midpoint,
        normalized_x,
        result,
    )

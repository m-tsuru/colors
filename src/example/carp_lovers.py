from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Literal

import cv2

# ファイルを直接実行した場合も、src内の共通モジュールを読み込めるようにする。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import colors

# Global parameters
GUI = True  # False: CUIで動作 (ssh利用の場合はこちら)。
TARGET_COLORS = ("red",)  # colors.COLOR_RANGES の色名を指定する。
WIDTH = colors.WIDTH
HEIGHT = colors.HEIGHT
BARSIZE = 40
START_SWITCH_PIN = 12
TURN_SPEED = 0.12
FORWARD_SPEED = 0.15
LEFT_THRESHOLD = 0.4
RIGHT_THRESHOLD = 0.6
KSIZE = max(1, WIDTH // 53)
OPENING = colors.MorphologyConfig(erode=True, dilate=True, kernel_size=KSIZE)
CLOSING = colors.MorphologyConfig(
    erode=True,
    dilate=True,
    kernel_size=KSIZE,
    order="dilate-erode",
)


def get_centroid_direction(cx: float, width: int) -> Literal["left", "center", "right"]:
    """画素単位の重心X座標を、画像幅に対する左・中央・右に分類する。"""
    if width <= 0:
        msg = "width must be positive"
        raise ValueError(msg)
    if not 0 <= cx < width:
        msg = "cx must be within the image width"
        raise ValueError(msg)

    normalized_x = cx / width
    if normalized_x <= LEFT_THRESHOLD:
        return "left"
    if normalized_x >= RIGHT_THRESHOLD:
        return "right"
    return "center"


def cap_sleep(cap: cv2.VideoCapture, n: int) -> None:
    """指定フレーム数を読み捨て、GUI有効時のみ表示する。"""
    for _ in range(n):
        ok, frame = cap.read()
        if not ok or frame is None:
            msg = "Failed to capture frame from camera"
            raise RuntimeError(msg)
        if GUI:
            cv2.imshow("frame0", frame)
            cv2.waitKey(5)


def print_bar(value: float) -> None:
    i = int(value * BARSIZE + 0.5)
    bar = "|" + "-" * i + "*" + "-" * (BARSIZE - i) + "|"
    print(bar)


def run_tracking(cap: cv2.VideoCapture, target_colors: tuple[str, ...]) -> None:
    from RPi import GPIO  # noqa: PLC0415

    import r3pi  # noqa: PLC0415

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            msg = "Failed to capture frame from camera"
            raise RuntimeError(msg)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = colors.create_color_mask(hsv, target_colors[0])
        for color_name in target_colors[1:]:
            mask = cv2.bitwise_or(mask, colors.create_color_mask(hsv, color_name))

        # 元のオープニング→クロージングの順序を維持する。
        mask = colors.apply_morphology(mask, OPENING)
        mask = colors.apply_morphology(mask, CLOSING)
        # 面積ゼロや小さなノイズを除外し、最大領域の重心を優先する。
        centroids = colors.find_blob_centroids(mask)
        if centroids:
            cx = centroids[0].x
            width = frame.shape[1]
            direction = get_centroid_direction(cx, width)
            print_bar(cx / width)
            if direction == "right":
                r3pi.left_motor(TURN_SPEED)
                r3pi.right_motor(-TURN_SPEED)
            elif direction == "left":
                r3pi.left_motor(-TURN_SPEED)
                r3pi.right_motor(TURN_SPEED)
            else:
                r3pi.forward(FORWARD_SPEED)
        else:
            r3pi.stop()

        if GUI:
            cv2.imshow("frame0", colors.draw_centroids(frame, centroids))
            if cv2.waitKey(1) & colors.KEY_MASK == colors.ESC_KEY:
                break
        if GPIO.input(START_SWITCH_PIN) == 0:
            r3pi.play("O4 T120 L16 ceg>crg>c8")
            break


def main() -> None:
    # インポートだけでGPIOやシリアル通信を開始しないよう、実行時に読み込む。
    from RPi import GPIO  # noqa: PLC0415

    import r3pi  # noqa: PLC0415

    target_colors = colors.validate_target_colors(TARGET_COLORS)
    cap = None
    try:
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(START_SWITCH_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        print("Push GPIO 12 white switch to start !")
        while GPIO.input(START_SWITCH_PIN) == 1:  # wait until switch ON
            time.sleep(0.1)
        while GPIO.input(START_SWITCH_PIN) == 0:  # wait until switch OFF
            time.sleep(0.1)
        time.sleep(1.0)

        r3pi.init()
        r3pi.cls()
        r3pi.play("O5 T120 L16 ceg>crg>c8")
        time.sleep(1.0)

        cap = colors.open_camera(colors.CAMERA_INDEX, WIDTH, HEIGHT)
        cap_sleep(cap, 30)

        run_tracking(cap, target_colors)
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

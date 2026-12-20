"""p1이 만든 NPZ에서 손 관절 21개를 정면(XY)과 옆면(ZY)으로 확인합니다.

python utils/viser_test.py
python utils/viser_test.py "data/raw_keypoints/KICK/예시.mp4.npz" --frame 12 --png "관절.png"
"""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

# 손바닥, 엄지, 검지, 중지, 약지, 새끼손가락 순서
CHAINS = (
    (0, 5, 9, 13, 17, 0),
    (0, 1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)
COLORS = (
    (180, 170, 150),
    (85, 165, 252),
    (113, 217, 246),
    (165, 222, 89),
    (243, 172, 97),
    (229, 155, 229),
)
TITLE = "AirDrum | Hand keypoints"


def read_clip(path):
    """미검출 프레임도 원래 위치에 남겨서 추적 누락을 볼 수 있게 합니다."""
    with np.load(path, allow_pickle=False) as z:
        count = int(z["frame_count"].item())
        fps = float(z["fps"].item())
        rows = z["data"]
    if count < 1 or rows.ndim != 2 or rows.shape[1] != 5:
        raise ValueError("p1 출력 형식(frame_count, fps, data 5열)을 확인해 주세요.")
    ids = rows[:, :2]
    if (
        not np.isfinite(rows).all()
        or (ids < 0).any()
        or (ids >= (count, 21)).any()
        or (ids != np.floor(ids)).any()
    ):
        raise ValueError("프레임 번호, 관절 번호 또는 좌표가 올바르지 않습니다.")
    if len(np.unique(ids, axis=0)) != len(rows):
        raise ValueError("같은 프레임에 중복된 관절 번호가 있습니다.")
    seq = np.full((count, 21, 3), np.nan)
    frames, joints = ids.astype(int).T
    seq[frames, joints] = rows[:, 2:]
    if not np.isfinite(fps) or fps <= 0:
        print("촬영 속도 정보가 없어 초당 30프레임으로 재생합니다.")
        fps = 30.0
    return seq, fps


def draw(cv, pose, frame, total, fps, scale, export=False):
    canvas = np.full((550, 960, 3), (36, 27, 21), dtype=np.uint8)
    white, muted = (249, 246, 236), (194, 175, 152)

    def label(text, x, y, size=0.55, color=white):
        cv.putText(canvas, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA)

    label("AIR DRUM   /   21 HAND LANDMARKS", 28, 37, 0.68)
    label(f"Frame {frame} / {total - 1}      {frame / fps:.2f} s", 660, 37)
    cv.line(canvas, (480, 64), (480, 480), (79, 66, 54), 1)
    for axis, cx, title in [(0, 240, "FRONT   X / Y"), (2, 720, "SIDE   Z / Y")]:
        label(title, cx - 210, 82, 0.5, muted)
        if not np.isfinite(pose).all():
            label("Hand tracking incomplete", cx - 132, 278, 0.6, (110, 168, 255))
            continue
        # p1 추출 때 이미 Y축을 위쪽 양수로 바꾸었으므로 화면에 그릴 때만 부호를 바꿉니다.
        xy = pose[:, [axis, 1]] * (scale, -scale) + (cx, 286)
        points = np.rint(xy).astype(np.int32)
        for chain, color in zip(CHAINS, COLORS):
            cv.polylines(canvas, [points[list(chain)]], False, color, 3, cv.LINE_AA)
        for i, (x, y) in enumerate(points):
            cv.circle(canvas, (x, y), 4, white, -1, cv.LINE_AA)
            if i in (0, 4, 8, 12, 16, 20):
                label(str(i), x + 7, y - 5, 0.42)
    if export:
        label(
            "0  Wrist       4  Thumb       8  Index       12  Middle       16  Ring       20  Little finger",
            30,
            526,
            0.52,
            muted,
        )
    else:
        label(
            "SPACE  Play / pause         A  Previous         D  Next         Q  Quit",
            30,
            526,
            0.52,
            muted,
        )
    return canvas


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", type=Path, nargs="?", help="생략하면 data 폴더의 첫 손 관절 NPZ 선택")
    parser.add_argument("--frame", type=int, default=0, help="시작 프레임 번호 (0부터 시작)")
    parser.add_argument("--png", type=Path, help="창을 띄우지 않고 지정한 프레임을 PNG로 저장")
    args = parser.parse_args()
    path = args.file
    if path is None:
        data = Path(__file__).resolve().parents[1] / "data"
        path = next(iter(sorted(data.glob("*keypoints/*/*.npz"))), None)
        if path is None:
            parser.error("먼저 p1을 실행하거나 NPZ 파일 경로를 입력하세요.")
    try:
        seq, fps = read_clip(path)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, BadZipFile) as error:
        parser.error(f"관절 파일을 읽지 못했습니다. {error}")
    i = args.frame
    if not 0 <= i < len(seq):
        parser.error(f"프레임은 0부터 {len(seq) - 1}까지 선택하세요.")
    if args.png and args.png.suffix.lower() != ".png":
        parser.error("--png 출력 파일의 확장자를 .png로 지정하세요.")
    try:
        import cv2 as cv
    except ImportError:
        parser.error("먼저 requirements.txt의 OpenCV를 설치하세요.")
    valid = np.isfinite(seq).all(axis=(1, 2))
    print(f"{path} | 전체 {len(seq)}프레임, 손 검출 {valid.sum()}프레임, {fps:.2f} fps")
    # 전 구간에 같은 배율을 적용해 화면이 프레임마다 확대·축소되지 않게 합니다.
    scale = 178 / max(np.abs(seq[valid]).max(initial=0.0), 1e-6)
    if args.png:
        canvas = draw(cv, seq[i], i, len(seq), fps, scale, export=True)
        ok, encoded = cv.imencode(".png", canvas)
        if not ok:
            parser.error("PNG 변환에 실패했습니다.")
        args.png.parent.mkdir(parents=True, exist_ok=True)
        args.png.write_bytes(encoded.tobytes())
        print("저장 완료", args.png)
        return
    print("Space 재생·일시정지  |  A 이전  |  D 다음  |  Q 종료")
    playing = True
    try:
        while True:
            cv.imshow(TITLE, draw(cv, seq[i], i, len(seq), fps, scale))
            key = cv.waitKey(max(1, round(1000 / fps)) if playing else 40) & 255
            if key in (27, ord("q"), ord("Q")) or cv.getWindowProperty(TITLE, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                playing = not playing
            elif chr(key).lower() in ("a", "d"):
                playing = False
                i = (i + (1 if chr(key).lower() == "d" else -1)) % len(seq)
            elif playing:
                i = (i + 1) % len(seq)
    finally:
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()

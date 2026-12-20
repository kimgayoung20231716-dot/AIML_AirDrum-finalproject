"""웹캠으로 한 번에 한 가지 손 모양을 촬영합니다. 음성은 저장하지 않습니다."""

import argparse
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2

ROOT = Path(__file__).resolve().parents[1]
KEYS = {ord("1"): "KICK", ord("2"): "SNARE", ord("3"): "CYMBAL"}
WINDOW = "Air Drum | Capture"
FPS, SECONDS, COUNTDOWN = 30, 3, 2


def show(camera, status, counts, mode):
    ok, frame = camera.read()
    now = perf_counter()
    if not ok:
        raise RuntimeError("웹캠을 읽지 못했습니다. 다른 카메라 앱을 닫고 다시 시도하세요.")
    # 녹화용 영상에는 미리보기 안내문과 좌우 반전을 적용하지 않습니다.
    h, w = frame.shape[:2]
    scale = min(1.0, 800 / max(h, w))
    size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
    if size != (w, h):
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    pad = max(0, (800 - size[0]) // 2)
    preview = cv2.copyMakeBorder(frame, 80, 46, pad, pad, cv2.BORDER_CONSTANT, value=(34, 29, 23))
    lines = [
        (27, f"[{mode}]   1 KICK   2 SNARE   3 CYMBAL   |   Q / Esc: quit"),
        (60, "Hold ONE hand sign steady for 3 s. Keep fingertips in view."),
        (preview.shape[0] - 15, status + "     " + "   ".join(f"{k}: {v}" for k, v in counts.items())),
    ]
    for y, text in lines:
        cv2.putText(
            preview,
            text,
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (96, 222, 255) if y > 60 else (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imshow(WINDOW, preview)
    key = cv2.waitKey(1) & 255
    if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        raise KeyboardInterrupt
    return now, frame, key


def capture(camera, label, counts, mode):
    # 실제 경과 시간에 맞춰 가장 가까운 프레임으로 30 fps를 구성합니다.
    start = perf_counter() + COUNTDOWN
    frames, samples = [], 0
    last_t, last_frame = 0.0, None
    while len(frames) < FPS * SECONDS:
        elapsed = perf_counter() - start
        status = (
            f"Ready {label}   {-elapsed:.1f}"
            if elapsed < 0
            else f"REC {label}   {max(0, SECONDS - elapsed):.1f}"
        )
        now, frame, _ = show(camera, status, counts, mode)
        t = now - start
        if t < 0:
            continue
        if t - last_t > 0.30:
            return []  # 긴 유실 구간을 인위적으로 채우지 않습니다.
        samples += 1
        while len(frames) < FPS * SECONDS and len(frames) / FPS <= t:
            target = len(frames) / FPS
            use_previous = last_frame is not None and target - last_t <= t - target
            frames.append(last_frame if use_previous else frame)
        last_t, last_frame = t, frame
    print(f"{label}: camera {samples / SECONDS:.1f} fps -> output {FPS} fps")
    return frames if samples >= 12 * SECONDS else []


def save_clip(label, frames, video_dir):
    # Windows에서 상위 폴더가 한글이어도 OpenCV에는 영문 상대 경로만 전달합니다.
    h, w = frames[0].shape[:2]
    with TemporaryDirectory(dir=".") as folder:
        path = Path(os.path.relpath(folder)) / "take.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        try:
            if not writer.isOpened():
                raise RuntimeError("MP4 인코더를 열지 못했습니다. OpenCV 설치를 확인하세요.")
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        check = cv2.VideoCapture(str(path))
        try:
            if int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != len(frames) or not check.read()[0]:
                raise RuntimeError("녹화 파일 검증에 실패했습니다. 저장 공간을 확인하세요.")
        finally:
            check.release()
        name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        dest = video_dir / label / f"{label}_{name}.mp4"
        with dest.open("xb") as output:
            output.write(path.read_bytes())
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="웹캠 번호 (기본값 0)")
    parser.add_argument("--test", action="store_true", help="최종 테스트용 영상을 별도 저장")
    args = parser.parse_args()
    os.chdir(ROOT)
    mode = "TEST" if args.test else "TRAIN"
    video_dir = ROOT / "data" / ("test_videos" if args.test else "raw_videos")
    counts = {}
    for label in KEYS.values():
        directory = video_dir / label
        directory.mkdir(parents=True, exist_ok=True)
        counts[label] = len(list(directory.glob("*.mp4")))
    print(f"[{mode}] 저장 위치 {video_dir.relative_to(ROOT)}")
    print("추천 손 모양은 1 킥(주먹) / 2 스네어(V) / 3 심벌즈(손바닥 펴기)입니다.")
    print("직접 정한 손 모양도 가능합니다. 학습과 테스트에서 같은 번호에 같은 손 모양을 쓰세요.")
    print("2초 준비 후 한 손만 화면에 보이게 하고 3초간 모양을 유지하세요. Q 또는 Esc로 종료합니다.")
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise RuntimeError("웹캠 연결·권한을 확인하거나 --camera 1 로 시도하세요.")
        status = "Select 1 / 2 / 3"
        while True:
            _, _, key = show(camera, status, counts, mode)
            if key not in KEYS:
                continue
            label = KEYS[key]
            frames = capture(camera, label, counts, mode)
            if not frames:
                status = "Low FPS - retry"
                print("프레임 부족으로 저장하지 않았습니다. 조명을 밝게 하고 다시 촬영하세요.")
                continue
            dest = save_clip(label, frames, video_dir)
            del frames
            counts[label] += 1
            status = "Saved " + label
            print("저장 완료", dest.relative_to(ROOT))
    except KeyboardInterrupt:
        print("촬영 종료. 진행 중이던 영상은 저장하지 않았습니다.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, cv2.error) as exc:
        raise SystemExit(str(exc))

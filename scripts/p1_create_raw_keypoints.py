"""수업 p1의 전신 포즈를 한 손의 21개 관절로 바꾸고 로컬 영상을 동작별로 처리한다."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import cv2

import numpy as np

if __package__:
    from .hand import detect, tracker
    from .p1_2_post_processing import report
    from .p2_create_dataset import CLASSES, ROOT
else:
    from hand import detect, tracker
    from p1_2_post_processing import report
    from p2_create_dataset import CLASSES, ROOT

EXT = {".mp4", ".avi", ".mov", ".m4v", ".mkv", ".webm"}
# Hands의 full 모델로 통일한다.
COMPLEXITY = 1


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_3d_keypoints(video, target, digest):
    # 영상 간 트래킹 정보가 이어지지 않도록 파일마다 새 Hands 객체를 만든다.
    with tempfile.TemporaryDirectory(dir=".") as folder:
        rel = os.path.relpath(video)
        if not rel.isascii():
            safe = Path(os.path.relpath(folder)) / ("input" + video.suffix)
            shutil.copyfile(video, safe)
            rel = str(safe)
        cap = cv2.VideoCapture(rel)
        rows, idx = [], 0
        try:
            if not cap.isOpened():
                raise ValueError(
                    "영상을 열 수 없습니다. H.264 MP4로 변환하거나 영문 파일명을 사용하세요."
                )
            fps = cap.get(cv2.CAP_PROP_FPS)
            with tracker() as hands:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    xyz, _ = detect(frame, hands)
                    if xyz is not None:
                        for i, point in enumerate(xyz):
                            rows.append((idx, i, *point))
                    idx += 1
        finally:
            cap.release()
        if not idx:
            raise ValueError("읽은 프레임이 없습니다. 동영상 코덱을 확인하세요.")
        target.parent.mkdir(parents=True, exist_ok=True)
        local = Path(folder) / "pose.npz"
        np.savez_compressed(
            local,
            data=np.asarray(rows, dtype=np.float32).reshape(-1, 5),
            frame_count=idx,
            fps=fps,
            sha256=digest,
            complexity=COMPLEXITY,
            joints=21,
        )
        os.replace(local, target)


def run(test=False):
    os.chdir(ROOT)
    src = ROOT / "data" / ("test_videos" if test else "raw_videos")
    dest = ROOT / "data" / ("test_keypoints" if test else "raw_keypoints")
    dest.mkdir(parents=True, exist_ok=True)
    index = dest / "index.json"
    paths = []
    for name in CLASSES:
        (src / name).mkdir(parents=True, exist_ok=True)
        paths.extend(
            sorted(p for p in (src / name).iterdir() if p.is_file() and p.suffix.lower() in EXT)
        )
    if not paths:
        raise SystemExit(f"{src.relative_to(ROOT)} 아래 SNARE, CYMBAL, KICK 폴더에 영상을 넣으세요.")
    hashes = ROOT / "data/dataset/video_hashes.json"
    seen = json.loads(hashes.read_text(encoding="utf-8")) if test and hashes.exists() else {}
    included = []
    for n, path in enumerate(paths, 1):
        relative = path.relative_to(src).as_posix()
        output = dest / (relative + ".npz")
        digest = fingerprint(path)
        if digest in seen:
            raise SystemExit(
                f"동일한 영상 파일이 중복됩니다: {relative} / {seen[digest]}. "
                "중복을 정리하고 다시 실행하세요."
            )
        seen[digest] = relative
        print(f"[{n}/{len(paths)}] {relative}", flush=True)
        reuse = False
        if output.is_file():
            try:
                with np.load(output, allow_pickle=False) as old:
                    reuse = (
                        str(old["sha256"]) == digest
                        and int(old["complexity"]) == COMPLEXITY
                        and int(old["joints"]) == 21
                    )
            except (ValueError, OSError, KeyError):
                pass
        if not reuse:
            try:
                extract_3d_keypoints(path, output, digest)
            except (ValueError, cv2.error) as exc:
                raise SystemExit(f"{relative} 처리 실패: {exc}") from exc
        included.append(output.relative_to(dest).as_posix())
    index.write_text(json.dumps(included, ensure_ascii=False, indent=2), encoding="utf-8")
    report(test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="별도의 최종 테스트 영상만 처리")
    run(parser.parse_args().test)

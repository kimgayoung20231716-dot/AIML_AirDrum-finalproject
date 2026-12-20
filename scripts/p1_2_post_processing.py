"""수업 p1_2의 지면 보정 대신 손목 중심 정규화와 검출 상태를 확인한다."""

import argparse
import csv

import numpy as np

if __package__:
    from .p2_create_dataset import (
        ROOT,
        SEQ_LENGTH,
        STRIDE,
        create_sequences,
        key_files,
        load_raw_keypoints,
    )
else:
    from p2_create_dataset import (
        ROOT,
        SEQ_LENGTH,
        STRIDE,
        create_sequences,
        key_files,
        load_raw_keypoints,
    )


def report(test=False):
    folder = ROOT / "data" / ("test_keypoints" if test else "raw_keypoints")
    out = ROOT / "results" / ("test_quality.csv" if test else "quality.csv")
    out.parent.mkdir(exist_ok=True)
    files = key_files(folder)
    if not files:
        raise SystemExit("키포인트가 없습니다. 먼저 손 모양 영상을 처리하세요.")
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "source",
                "label",
                "fps",
                "decoded_frames",
                "hand_frames",
                "missing_frames",
                "candidate_windows",
                "usable_windows",
                "review",
            ]
        )
        for p in files:
            motion = load_raw_keypoints(p)  # p2와 같은 정규화 사용
            total = len(motion)
            valid = int(np.isfinite(motion).all(axis=(1, 2)).sum())
            count = len(create_sequences(motion))
            raw_count = max(0, (total - SEQ_LENGTH) // STRIDE + 1)
            with np.load(p, allow_pickle=False) as data:
                fps = float(data["fps"]) if "fps" in data else 0.0
            name = p.relative_to(folder).as_posix().removesuffix(".npz")
            check = "NO_WINDOW" if not count else ("CHECK" if valid < 0.9 * total else "OK")
            writer.writerow(
                [
                    name,
                    p.parent.name,
                    round(fps, 2),
                    total,
                    valid,
                    total - valid,
                    raw_count,
                    count,
                    check,
                ]
            )
            print(f"{name} | 손 검출 {valid}/{total} | 유효 구간 {count}/{raw_count} | {check}")
    print(f"기록: {out.relative_to(ROOT)}")
    print("손을 검출한 프레임 수입니다. 손 모양 분류 정확도는 학습 뒤 별도로 봅니다.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    report(parser.parse_args().test)

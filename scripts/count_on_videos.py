"""학습 없이 COUNT 규칙(finger_count.py)만으로 새 데이터 39편의 손가락 수를 판정한다.

python scripts/count_on_videos.py
각 프레임에서 검지~소지의 펴짐 패턴을 구하고, 1·2·3개 중 가장 많이 나온 개수를 영상의 예측으로 쓴다.
MLP와 같은 영상(학습·검증 30편, 테스트 9편)에서 규칙 방식의 정확도와 보류 비율을 비교하기 위한 진단이다.
"""

import collections
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .finger_count import PATTERNS, finger_pattern
else:
    from finger_count import PATTERNS, finger_pattern

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "count_rule"
NAMES = {1: "KICK", 2: "SNARE", 3: "CYMBAL"}
TRUTH = {v: k for k, v in NAMES.items()}
CONDITIONS = ("정면", "멀리", "가까이", "옆으로 회전", "앞으로 기울임")


def frames(path):
    with np.load(path, allow_pickle=False) as f:
        rows = f["data"]
        total = int(f["frame_count"]) if "frame_count" in f else int(rows[:, 0].max()) + 1
    xyz = np.full((total, 21, 3), np.nan, np.float32)
    xyz[rows[:, 0].astype(int), rows[:, 1].astype(int)] = rows[:, 2:5]
    return xyz


def condition(split, idx):
    if split == "test":
        return {31: "테스트 정면", 32: "테스트 정면", 33: "테스트 정면"}.get(
            idx, "테스트 기울임" if idx <= 36 else "테스트 비스듬"
        )
    return CONDITIONS[((idx - 1) % 15) // 3]


def main():
    rows = []
    for split, folder in (("trainval", "raw_keypoints"), ("test", "test_keypoints")):
        for path in sorted((ROOT / "data" / folder).glob("*/*.npz")):
            label = path.parent.name
            idx = int(path.name.split("_")[1].split(".")[0])
            counts = collections.Counter()
            for p in frames(path):
                pat = finger_pattern(p) if np.isfinite(p).all() else None
                counts[PATTERNS.get(pat, "?") if pat else "-"] += 1
            n = sum(counts.values())
            notes = {k: counts[k] for k in (1, 2, 3)}
            pred = NAMES[max(notes, key=notes.get)] if any(notes.values()) else "NONE"
            rows.append(
                [
                    split,
                    path.name.removesuffix(".npz"),
                    condition(split, idx),
                    label,
                    pred,
                    int(pred == label),
                    n,
                    counts[TRUTH[label]] / n,
                    counts["?"] / n,
                    *(counts[k] for k in (0, 1, 2, 3, 4, "?", "-")),
                ]
            )
    OUT.mkdir(parents=True, exist_ok=True)
    head = [
        "split", "source", "condition", "actual", "predicted", "correct", "frames",
        "correct_frame_ratio", "unclear_ratio",
        "n_fist", "n_1", "n_2", "n_3", "n_open", "n_unclear", "n_missing",
    ]
    with (OUT / "videos.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    summary = []
    for split in ("trainval", "test"):
        part = [r for r in rows if r[0] == split]
        summary.append(
            [
                split,
                sum(r[5] for r in part),
                len(part),
                float(np.mean([r[7] for r in part])),
                float(np.mean([r[8] for r in part])),
            ]
        )
        print(f"{split}: 영상 {summary[-1][1]}/{summary[-1][2]}, 정답 프레임 비율 {summary[-1][3]:.1%}, 보류 {summary[-1][4]:.1%}")
    with (OUT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "correct", "videos", "mean_correct_frame_ratio", "mean_unclear_ratio"])
        w.writerows(summary)
    for r in rows:
        if not r[5] or r[7] < 0.8:
            print("확인:", r[1], r[2], r[3], "->", r[4], f"정답 프레임 {r[7]:.0%} 보류 {r[8]:.0%}")


if __name__ == "__main__":
    main()

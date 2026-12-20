"""수업 p2 기반. 원본 영상별로 먼저 분리하고, 연속 30프레임 구간만 사용한다."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .hand import normalize
else:
    from hand import normalize

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"
CLASSES = ("CYMBAL", "KICK", "SNARE")  # 수업 코드의 폴더 이름 오름차순
SEQ_LENGTH, STRIDE, VAL_RATIO, SEED = 30, 15, 0.2, 42


def load_raw_keypoints(path):
    """손 좌표 NPZ의 원본 프레임 번호로 복원한다. 손 미검출 프레임은 NaN으로 남긴다."""
    with np.load(path, allow_pickle=False) as f:
        rows = f["data"]
        total = (
            int(f["frame_count"])
            if "frame_count" in f
            else (int(rows[:, 0].max()) + 1 if len(rows) else 0)
        )
    motion = np.full((total, 21, 3), np.nan, np.float32)
    if len(rows):
        if rows.ndim != 2 or rows.shape[1] != 5:
            raise ValueError(f"5열 손 키포인트 형식인지 확인하세요: {path}")
        motion[rows[:, 0].astype(int), rows[:, 1].astype(int)] = rows[:, 2:5]
    return normalize(motion)


def create_sequences(motion):
    if motion.ndim != 3 or motion.shape[1:] != (21, 3):
        raise ValueError(f"좌표 배열 모양 오류: {motion.shape}")
    clips = []
    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        block = motion[start : start + SEQ_LENGTH]
        if np.isfinite(block).all():
            clips.append(block)
    return np.asarray(clips, dtype=np.float32).reshape(-1, SEQ_LENGTH, 63)


def key_files(folder):
    # 원본 삭제/이동 시 이전 실행의 남은 NPZ가 다시 학습에 들어가지 않게 한다.
    index = folder / "index.json"
    if index.exists():
        names = json.loads(index.read_text(encoding="utf-8"))
        return [folder / name for name in names]
    return [p for name in CLASSES for p in sorted((folder / name).glob("*.npz"))]


def split_video_paths(paths, rng):
    paths = list(paths)
    rng.shuffle(paths)
    n_val = min(max(1, round(len(paths) * VAL_RATIO)), len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def source_name(path):
    return path.relative_to(INPUT_DIR).as_posix().removesuffix(".npz")


def previous_split(usable, hashes):
    """기존 영상의 순서와 검증 영상을 유지한다. 삭제·교체된 원본은 조용히 넘기지 않는다."""
    split_path = ROOT / "results" / "capture_split.csv"
    hash_path = OUTPUT_DIR / "video_hashes.json"
    if not split_path.is_file() or not hash_path.is_file():
        raise SystemExit("고정할 분할이 없습니다. 처음 한 번은 --freeze-split 없이 p2를 실행하세요.")
    old_hashes = json.loads(hash_path.read_text(encoding="utf-8"))
    available = {source_name(p): (p, x) for pairs in usable.values() for p, x in pairs}
    old = {k: {"train": [], "val": []} for k in CLASSES}
    with split_path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            src, label, split = row["source"], row["label"], row["split"]
            if src not in available:
                raise SystemExit(f"기존 원본이 중복되었거나 누락되었습니다. 분할 유지 불가: {src}")
            p, x = available.pop(src)
            if label != p.parent.name or split not in ("train", "val") or len(x) != int(row["windows"]):
                raise SystemExit(f"기존 라벨, 분할 또는 유효 구간 수가 바뀌었습니다: {src}")
            old[label][split].append((p, x))
    if any(hashes.get(digest) != name for digest, name in old_hashes.items()):
        raise SystemExit("기존 영상이 교체되었습니다. 원본 영상과 분할표를 먼저 확인하세요.")
    for label, groups in old.items():
        if not groups["train"] or not groups["val"]:
            raise SystemExit(f"기존 분할표에서 {label} 학습·검증 영상이 누락되었습니다.")
    for p, x in available.values():
        old[p.parent.name]["train"].append((p, x))
    print(f"기존 검증 분할 유지. 추가된 학습 영상 {len(available)}개.")
    return old


def apply_review(groups):
    """촬영 안내 라벨의 검수표를 반영한다. 원본 파일과 분할은 바꾸지 않는다."""
    file = ROOT / "data" / "label_review.csv"
    if not file.exists():
        return groups
    with file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    changes = {r["source"]: r for r in rows}
    revised = {k: {"train": [], "val": []} for k in CLASSES}
    for name, group in groups.items():
        for split in ("train", "val"):
            for path, samples in group[split]:
                r = changes.pop(source_name(path), None)
                new = name
                if r:
                    with np.load(path, allow_pickle=False) as z:
                        if str(z["sha256"]) != r["sha256"] or name != r["prompt"]:
                            raise ValueError(f"검수한 원본과 일치하지 않음: {path.name}")
                    new = r["reviewed"]
                    print(f"검수 {path.name} | {name} -> {new}")
                    if new == "EXCLUDE":
                        continue
                    if new not in CLASSES:
                        raise ValueError("검수표 클래스 오류")
                revised[new][split].append((path, samples))
    if changes:
        raise ValueError("검수표의 원본을 확인하세요: " + str(list(changes)))
    return revised


def build_dataset(freeze_split=False, prompt_labels=False):
    rng = np.random.default_rng(SEED)
    labels = {name: i for i, name in enumerate(CLASSES)}
    usable = {name: [] for name in CLASSES}
    seen = {}
    for p in key_files(INPUT_DIR):
        name = p.parent.name
        if name not in labels:
            raise SystemExit(f"잘못된 분류 폴더: {p}")
        clips = create_sequences(load_raw_keypoints(p))
        if not len(clips):
            print("사용 가능한 구간 없음:", source_name(p))
            continue
        with np.load(p, allow_pickle=False) as f:
            fingerprint = str(f["sha256"]) if "sha256" in f else None
        if fingerprint:
            if fingerprint in seen:
                raise SystemExit(f"동일 영상 중복: {seen[fingerprint]}, {p.name}")
            seen[fingerprint] = source_name(p)
        usable[name].append((p, clips))
    counts = {name: len(items) for name, items in usable.items()}
    print("사용 가능한 원본 영상 수:", counts)
    if min(counts.values()) < 2:
        raise SystemExit(
            "연습 학습은 동작별로 유효한 영상이 최소 2개 필요합니다. "
            "results/quality.csv를 보고 보충한 후 3번을 다시 실행하세요."
        )
    if min(counts.values()) < 5:
        print("주의: 예비 연습입니다. 과제 기준은 각 동작마다 서로 다른 영상 5개 이상입니다.")
    if freeze_split:
        # 버전 관리된 촬영 목록에서는 검수 전 분할을 먼저 재구성해야 한다.
        fixed = previous_split(usable, seen)
    else:
        fixed = {}
        for name, items in usable.items():
            tr, val = split_video_paths(items, rng)
            fixed[name] = {"train": tr, "val": val}
    original = [
        [source_name(path), name, split, len(x)]
        for name, g in fixed.items()
        for split in ("train", "val")
        for path, x in g[split]
    ]
    (ROOT / "results").mkdir(exist_ok=True)
    with (ROOT / "results" / "capture_split.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "label", "split", "windows"])
        w.writerows(original)
    if not prompt_labels:
        fixed = apply_review(fixed)
    arrays = {"train": [], "val": []}
    report = []
    for name, items in usable.items():
        tr, val = fixed[name]["train"], fixed[name]["val"]
        print(f"{name}: 학습 영상 {len(tr)}개 / 검증 영상 {len(val)}개")
        for split, group in [("train", tr), ("val", val)]:
            for path, clips in group:
                arrays[split].append((source_name(path), labels[name], clips))
                report.append([source_name(path), name, split, len(clips)])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, rows in arrays.items():
        X = np.concatenate([clips for _, _, clips in rows])
        y = np.asarray([lab for _, lab, clips in rows for _ in clips], dtype=np.int64)
        sources = [name for name, _, clips in rows for _ in clips]
        np.save(OUTPUT_DIR / f"X_{split}.npy", X)
        np.save(OUTPUT_DIR / f"y_{split}.npy", y)
        (OUTPUT_DIR / f"{split}_sources.json").write_text(
            json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"X_{split}: {X.shape}, y_{split}: {y.shape}")
    (OUTPUT_DIR / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "video_hashes.json").write_text(
        json.dumps(seen, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ROOT / "results").mkdir(exist_ok=True)
    with (ROOT / "results" / "split.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "label", "split", "windows"])
        writer.writerows(report)
    print("분할표: results/split.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freeze-split",
        action="store_true",
        help="기존 results/split.csv의 학습·검증 구성을 고정하고 새 영상만 학습에 추가",
    )
    parser.add_argument("--prompt-labels", action="store_true", help="검수 전 초기 라벨로 재현")
    args = parser.parse_args()
    build_dataset(freeze_split=args.freeze_split, prompt_labels=args.prompt_labels)

"""저장된 손 좌표로 세 모델을 비교하고 검증 결과만으로 선택한 뒤 테스트한다."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ["mlp", "mean", "geom"]


def run(name, *args):
    cmd = [sys.executable, "-X", "utf8", str(ROOT / "scripts" / (name + ".py")), *args]
    print("▷", name, " ".join(args), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def cv_scores():
    with (RESULTS / "pose_models" / "summary.csv").open(encoding="utf-8-sig") as f:
        return {row["model"]: float(row["accuracy"]) for row in csv.DictReader(f)}


def choose(criterion="cv"):
    # 사전에 정한 방식으로만 고른다.
    # cv: 촬영 자세 하나씩 뺀 5회 교차검증(30편) 정확도 → 검증 영상 → 검증 구간 → 작은 입력.
    # val: 검증 영상 6편 → 검증 구간 → 작은 입력 (수업 기본 기준).
    cv = cv_scores() if criterion == "cv" else {}

    def score(k):
        m = json.loads((RESULTS / k / "val_summary.json").read_text(encoding="utf-8"))
        base = (m["video_accuracy"], m["best_val_window_accuracy"], -m["input_features"])
        return ((cv[k],) + base) if cv else base

    selected = max(MODELS, key=score)
    (RESULTS / "selection.json").write_text(
        json.dumps(
            {
                "model": selected,
                "criterion": criterion,
                "rule": ("leave-one-pose-out CV accuracy, then " if cv else "")
                + "val video accuracy, then val window accuracy, then minimize input width, then first in mlp/mean/geom",
                "val_scores": {k: score(k) for k in MODELS},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("검증으로 선택한 모델", selected, flush=True)
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos", action="store_true", help="로컬 raw_videos와 test_videos에서 p1도 실행")
    ap.add_argument(
        "--freeze-split", action="store_true", help="기존 분할을 유지하고 새 원본을 학습에만 사용"
    )
    ap.add_argument(
        "--select", choices=("first", "loss"), default="loss", help="p3 가중치 저장 기준"
    )
    ap.add_argument(
        "--criterion", choices=("cv", "val"), default="cv", help="모델 선택 기준"
    )
    ap.add_argument("--validation-only", action="store_true", help="최종 테스트를 실행하지 않음")
    args = ap.parse_args()
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    if args.videos:
        run("p1_create_raw_keypoints")
    else:
        run("p1_2_post_processing")
    run("p2_create_dataset", *(["--freeze-split"] if args.freeze_split else []))
    with (RESULTS / "split.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for label in ("CYMBAL", "KICK", "SNARE"):
        count = sum(row["label"] == label for row in rows)
        if count < 5:
            raise SystemExit(
                f"{label} 유효한 영상이 {count}개입니다. 5개 이상 확보하고 다시 실행하세요."
            )
    for kind in MODELS:
        run("p3_train_mlp", "--model", kind, "--select", args.select)
    if args.criterion == "cv":
        run("pose_models")
    selected = choose(args.criterion)
    if args.validation_only:
        run("compare_models")
        return
    if args.videos:
        run("p1_create_raw_keypoints", "--test")
    else:
        run("p1_2_post_processing", "--test")
    run("p4_predict", "--model", selected)
    run("compare_models", "--test-model", selected)
    run("window_analysis")
    print("연주 명령: python scripts/airdrum.py --mode", selected)


if __name__ == "__main__":
    main()

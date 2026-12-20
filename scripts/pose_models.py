"""검수한 정답으로 촬영 안내 조건을 하나씩 뺀 5회 교차검증에서 세 MLP를 비교한다.

python scripts/pose_models.py
본 실험의 모델 선정이나 테스트에 사용하지 않는 보조 진단이다.
각 조건은 양손의 동일 촬영 지시로 묶고, 고정 30에폭 학습 후 평가한다.
"""

import torch

if __package__:
    from .pose_check import CONDITIONS, LABELS, prep, train, fit, load_videos
else:
    from pose_check import CONDITIONS, LABELS, prep, train, fit, load_videos

OUT = prep.ROOT / "results" / "pose_models"


def main():
    torch.set_num_threads(1)
    videos = load_videos()
    records, folds, totals = [], [], []
    for kind in ("mlp", "mean", "geom"):
        seen = set()
        correct = 0
        for fold, condition in enumerate(CONDITIONS):
            tr = [v for v in videos if v.fold != fold and v.reviewed != "EXCLUDE"]
            ev = [v for v in videos if v.fold == fold and v.reviewed != "EXCLUDE"]
            net = fit(tr, "reviewed", kind)
            hits = 0
            with torch.inference_mode():
                for item in ev:
                    if item.source in seen:
                        raise RuntimeError("동일 영상 중복 평가")
                    seen.add(item.source)
                    prob = net(item.x).softmax(1).mean(0)
                    label = LABELS[int(prob.argmax())]
                    hit = int(label == item.reviewed)
                    hits += hit
                    records.append(
                        [
                            kind,
                            fold + 1,
                            condition,
                            item.source,
                            len(item.x),
                            item.reviewed,
                            label,
                            hit,
                            *prob.tolist(),
                        ]
                    )
            correct += hits
            folds.append(
                [
                    kind,
                    fold + 1,
                    condition,
                    len(tr),
                    sum(len(v.x) for v in tr),
                    hits,
                    len(ev),
                    hits / len(ev),
                ]
            )
            print(f"{kind} | {condition} {hits}/{len(ev)}")
        if len(seen) != sum(v.reviewed != "EXCLUDE" for v in videos):
            raise RuntimeError("학습·검증 영상을 각각 한 번씩 평가해야 합니다.")
        totals.append(
            [
                kind,
                train.SEED,
                train.EPOCHS,
                train.BATCH_SIZE,
                train.LEARNING_RATE,
                correct,
                len(seen),
                correct / len(seen),
            ]
        )
        print(f"{kind} 합계 {correct}/{len(seen)} ({correct / len(seen):.1%})")
    OUT.mkdir(parents=True, exist_ok=True)
    train.write_csv(
        OUT / "predictions.csv",
        [
            "model",
            "fold",
            "condition",
            "source",
            "windows",
            "actual",
            "predicted",
            "correct",
            *["p_" + k for k in LABELS],
        ],
        records,
    )
    train.write_csv(
        OUT / "conditions.csv",
        [
            "model",
            "fold",
            "condition",
            "train_videos",
            "train_windows",
            "correct",
            "videos",
            "accuracy",
        ],
        folds,
    )
    train.write_csv(
        OUT / "summary.csv",
        [
            "model",
            "seed",
            "epochs",
            "batch_size",
            "learning_rate",
            "correct",
            "videos",
            "accuracy",
        ],
        totals,
    )


if __name__ == "__main__":
    main()

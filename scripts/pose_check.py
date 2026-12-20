"""촬영 안내 조건 하나를 통째로 남기는 5회 교차검증으로 라벨 검수의 영향을 살핀다.

python scripts/pose_check.py
학습·검증용 30편만 사용한다. 별도 테스트, 기존 가중치, 주 실험의 분할은 건드리지 않는다.
두 실험의 평가 기준은 모두 검수한 정답 29편이다. 모델은 매회 30에폭까지 훈련한다.
"""

import csv
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

if __package__:
    from . import p2_create_dataset as prep
    from . import p3_train_mlp as train
else:
    import p2_create_dataset as prep
    import p3_train_mlp as train

OUT = prep.ROOT / "results" / "pose_check"
CONDITIONS = ("정면", "멀리", "가까이", "옆으로 회전", "앞으로 기울임")
LABELS = list(prep.CLASSES)


@dataclass
class Video:
    source: str
    fold: int
    prompt: str
    reviewed: str
    x: torch.Tensor


def load_videos():
    with (prep.ROOT / "data" / "label_review.csv").open(encoding="utf-8-sig", newline="") as f:
        review = {row["source"]: row for row in csv.DictReader(f)}
    videos = {}
    hashes = set()
    for path in prep.key_files(prep.INPUT_DIR):
        src = prep.source_name(path)
        idx = int(path.name.split("_")[-1].split(".")[0])
        with np.load(path, allow_pickle=False) as raw:
            digest = str(raw["sha256"])
        if digest in hashes or idx in videos:
            raise ValueError(f"중복 원본 또는 번호: {src}")
        hashes.add(digest)
        label = path.parent.name
        mod = review.pop(src, None)
        if mod and (mod["sha256"] != digest or mod["prompt"] != label):
            raise ValueError(f"검수표와 다른 원본: {src}")
        clean = mod["reviewed"] if mod else label
        x = prep.create_sequences(prep.load_raw_keypoints(path))
        if not len(x) or clean not in LABELS + ["EXCLUDE"]:
            raise ValueError(f"입력 또는 검수 라벨 확인: {src}")
        # 1~15번과 16~30번에 똑같은 순서로 다섯 가지 안내를 제시했다.
        fold = ((idx - 1) % 15) // 3
        videos[idx] = Video(src, fold, label, clean, torch.from_numpy(x))
    if review or sorted(videos) != list(range(1, 31)):
        raise ValueError("촬영 안내 01~30번과 라벨 검수표가 필요합니다.")
    return [videos[i] for i in sorted(videos)]


def fit(samples, target, kind="mean"):
    torch.manual_seed(train.SEED)
    net = train.MODELS[kind](num_classes=len(LABELS))
    x = torch.cat([s.x for s in samples])
    y = torch.tensor([LABELS.index(getattr(s, target)) for s in samples for _ in range(len(s.x))])
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=train.BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(train.SEED),
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=train.LEARNING_RATE)
    loss = torch.nn.CrossEntropyLoss()
    net.train()
    for _ in range(train.EPOCHS):
        for features, labels in loader:
            optimizer.zero_grad()
            loss(net(features), labels).backward()
            optimizer.step()
    return net.eval()


def main():
    torch.set_num_threads(1)
    videos = load_videos()
    records, folds, totals = [], [], []
    for target in ["prompt", "reviewed"]:
        seen = set()
        correct = 0
        for fold, condition in enumerate(CONDITIONS):
            tr = [v for v in videos if v.fold != fold and getattr(v, target) != "EXCLUDE"]
            ev = [v for v in videos if v.fold == fold and v.reviewed != "EXCLUDE"]
            net = fit(tr, target)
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
                            target,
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
                    target,
                    fold + 1,
                    condition,
                    len(tr),
                    sum(len(v.x) for v in tr),
                    hits,
                    len(ev),
                    hits / len(ev),
                ]
            )
            print(f"{target} | {condition} {hits}/{len(ev)}")
        if len(seen) != 29:
            raise RuntimeError("검수한 29편을 각각 한 번씩 평가해야 합니다.")
        totals.append(
            [
                target,
                train.SEED,
                train.EPOCHS,
                train.BATCH_SIZE,
                train.LEARNING_RATE,
                correct,
                len(seen),
                correct / len(seen),
            ]
        )
        print(f"{target} 합계 {correct}/{len(seen)} ({correct / len(seen):.1%})")
    OUT.mkdir(parents=True, exist_ok=True)
    train.write_csv(
        OUT / "predictions.csv",
        [
            "train_labels",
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
            "train_labels",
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
            "train_labels",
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

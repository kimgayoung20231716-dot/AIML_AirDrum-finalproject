"""수업의 ActionMLP를 손 모양 분류에 맞춰 훈련한다. 비교 모델은 --model mean 과 --model geom."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
BATCH_SIZE, EPOCHS, LEARNING_RATE, SEED = 16, 30, 0.001, 42
SEQ_LENGTH, FEATURES = 30, 21 * 3  # 한 손의 점 21개 × (x, y, z)


def feature_info(kind):
    return dict(
        sequence_length=SEQ_LENGTH,
        features_per_frame=FEATURES,
        input_features=SEQ_LENGTH * FEATURES if kind == "mlp" else FEATURES,
    )


class ActionMLP(nn.Module):
    """수업 MLP의 입력을 손 좌표로 바꾼다. 1890 → 128 → 64 → 3."""

    def __init__(self, input_size=SEQ_LENGTH * FEATURES, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class MeanMLP(ActionMLP):
    """같은 30프레임의 시간축 평균을 이용한다. 63 → 128 → 64 → 3."""

    def __init__(self, num_classes=3):
        super().__init__(input_size=FEATURES, num_classes=num_classes)

    def forward(self, x):
        return self.network(x.mean(dim=1))


class GeomMLP(MeanMLP):
    """같은 63입력, 같은 신경망에서 좌표를 손바닥 기준점까지의 거리로 바꾼다."""

    def forward(self, x):
        # [B, T, 21, 3]에서 21점 각각의 손목·검지뿌리·소지뿌리까지 거리를 낸다.
        points = x.reshape(x.shape[0], x.shape[1], 21, 3)
        anchors = points[:, :, [0, 5, 17], :]
        distances = torch.linalg.vector_norm(points.unsqueeze(3) - anchors.unsqueeze(2), dim=-1)
        return self.network(distances.mean(dim=1).reshape(-1, FEATURES))


MODELS = {"mlp": ActionMLP, "mean": MeanMLP, "geom": GeomMLP}


def read_labels():
    path = DATA_DIR / "labels.json"
    if not path.is_file():
        raise SystemExit("먼저 python scripts/p2_create_dataset.py 를 실행하세요.")
    labels = json.loads(path.read_text(encoding="utf-8-sig"))
    if set(labels) != {"CYMBAL", "KICK", "SNARE"} or sorted(labels.values()) != [0, 1, 2]:
        raise SystemExit("labels.json의 세 클래스 이름과 번호를 확인하세요.")
    return labels


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def video_report(out, split, labels, sources, targets, probabilities, metadata):
    """한 원본에 속하는 여러 구간의 softmax 확률을 평균해 영상당 1표만 센다."""
    if not len(sources) or len(sources) != len(targets) or len(targets) != len(probabilities):
        raise ValueError("영상 경로, 정답, 예측 구간 개수가 일치하지 않거나 비어 있습니다.")
    classes = sorted(labels, key=labels.get)
    grouped = {}
    for i, source in enumerate(sources):
        grouped.setdefault(source, []).append(i)

    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    rows = []
    for source, indexes in grouped.items():
        true_ids = {int(targets[i]) for i in indexes}
        if len(true_ids) != 1:
            raise ValueError(f"한 영상에 서로 다른 정답이 들어 있습니다: {source}")
        true_id = true_ids.pop()
        probs = probabilities[indexes].mean(axis=0)
        pred_id = int(probs.argmax())
        cm[true_id, pred_id] += 1
        rows.append(
            [
                source,
                classes[true_id],
                classes[pred_id],
                int(true_id == pred_id),
                len(indexes),
                float(probs[pred_id]),
                *probs.tolist(),
            ]
        )
        print(
            f"  {source} | 정답 {classes[true_id]} | 예측 {classes[pred_id]} "
            f"({probs[pred_id]:.1%}) | 구간 {len(indexes)}개"
        )

    write_csv(
        out / f"{split}_predictions.csv",
        [
            "source",
            "actual",
            "predicted",
            "correct",
            "windows",
            "confidence",
            *["p_" + name for name in classes],
        ],
        rows,
    )
    write_csv(
        out / f"{split}_confusion.csv",
        ["actual/predicted", *classes],
        [[name, *cm[i].tolist()] for i, name in enumerate(classes)],
    )
    correct, total = int(cm.trace()), len(rows)
    summary = dict(
        metadata,
        split=split,
        video_correct=correct,
        videos=total,
        video_accuracy=correct / total,
        windows=len(sources),
        labels=labels,
    )
    (out / f"{split}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[{split}] 영상 단위 정확도 {correct}/{total} ({correct / total:.1%})")
    print("혼동 행렬 행=정답, 열=예측 |", " ".join(classes))
    print(cm)
    print("결과 폴더:", out)


def load_split(split, labels):
    x = np.load(DATA_DIR / f"X_{split}.npy", allow_pickle=False)
    y = np.load(DATA_DIR / f"y_{split}.npy", allow_pickle=False)
    if x.shape != (len(y), SEQ_LENGTH, FEATURES) or y.ndim != 1 or not np.isfinite(x).all():
        raise ValueError(f"{split} 입력 배열의 모양 또는 좌표를 확인하세요.")
    if set(y.tolist()) != set(labels.values()):
        raise ValueError(f"{split}에 세 클래스가 모두 있어야 합니다. p2 결과를 확인하세요.")
    return TensorDataset(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="mlp")
    parser.add_argument(
        "--select",
        choices=("first", "loss"),
        default="loss",
        help="first: 최고 검증 정확도에 처음 도달한 에폭, loss: 최고 정확도 에폭 중 검증 손실 최소",
    )
    args = parser.parse_args()
    kind, select = args.model, args.select
    labels = read_labels()
    train = load_split("train", labels)
    val = load_split("val", labels)
    sources = json.loads((DATA_DIR / "val_sources.json").read_text(encoding="utf-8-sig"))
    if len(sources) != len(val):
        raise SystemExit("검증 영상 목록과 구간 수가 다릅니다. p2를 다시 실행하세요.")

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MODELS[kind](num_classes=len(labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 세 모델에 동일한 순서로 학습 구간을 제공한다.
    train_loader = DataLoader(
        train, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED)
    )
    val_loader = DataLoader(val, batch_size=BATCH_SIZE, shuffle=False)
    print(
        f"{kind.upper()} | {device} | 입력 (N, {SEQ_LENGTH}, {FEATURES}) | "
        f"학습 {len(train)}구간, 검증 {len(val)}구간"
    )
    print("라벨:", labels)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"best_{kind}.pth"
    out = ROOT / "results" / kind
    out.mkdir(parents=True, exist_ok=True)

    best_acc, best_loss = -1.0, float("inf")
    history = []
    run_id = datetime.now(timezone.utc).isoformat()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss, train_correct = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(1) == y).sum().item()

        model.eval()
        val_loss, val_correct = 0.0, 0
        probabilities = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_loss += criterion(logits, y).item() * len(y)
                val_correct += (logits.argmax(1) == y).sum().item()
                probabilities.append(logits.softmax(1).cpu().numpy())

        train_loss, train_acc = train_loss / len(train), train_correct / len(train)
        val_loss, val_acc = val_loss / len(val), val_correct / len(val)
        if not np.isfinite([train_loss, val_loss]).all():
            raise SystemExit("학습 손실이 유한하지 않습니다. 입력 좌표를 확인하세요.")
        history.append([epoch, train_loss, train_acc, val_loss, val_acc])
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | train loss {train_loss:.4f}, acc {train_acc:.1%} "
            f"| val loss {val_loss:.4f}, acc {val_acc:.1%}"
        )
        # first: 수업 기준과 같이 검증 구간 정확도가 가장 높았던 첫 에폭.
        # loss: 정확도가 같으면 검증 손실이 더 낮은 에폭으로 갱신해 확신도가 낮은 초기 가중치를 피한다.
        better = val_acc > best_acc or (
            select == "loss" and val_acc == best_acc and val_loss < best_loss
        )
        if better:
            best_acc, best_loss = val_acc, val_loss
            best_probs = np.concatenate(probabilities)
            info = dict(
                model=kind,
                run_id=run_id,
                best_epoch=epoch,
                best_val_window_accuracy=best_acc,
                best_val_loss=val_loss,
                select=select,
                train_windows=len(train),
                seed=SEED,
                batch_size=BATCH_SIZE,
                epochs=EPOCHS,
                learning_rate=LEARNING_RATE,
                **feature_info(kind),
            )
            torch.save(dict(info, labels=labels, state_dict=model.state_dict()), path)

    write_csv(
        out / "epochs.csv",
        ["epoch", "train_loss", "train_window_accuracy", "val_loss", "val_window_accuracy"],
        history,
    )
    print(f"선택 에폭 {info['best_epoch']} | 최고 검증 구간 정확도 {best_acc:.1%}")
    print("저장한 모델:", path)
    video_report(out, "val", labels, sources, val.tensors[1].numpy(), best_probs, info)


if __name__ == "__main__":
    main()

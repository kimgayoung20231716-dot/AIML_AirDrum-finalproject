"""실시간 후보를 보류하는 임계값과 테스트 오인식의 구간별 근거를 확인한다."""

from pathlib import Path
import csv
import json
import numpy as np
import torch

if __package__:
    from .p4_predict import load_model, test_files
    from .p2_create_dataset import load_raw_keypoints, create_sequences, STRIDE, SEQ_LENGTH
else:
    from p4_predict import load_model, test_files
    from p2_create_dataset import load_raw_keypoints, create_sequences, STRIDE, SEQ_LENGTH

root = Path(__file__).resolve().parents[1]
result = root / "results"
data = root / "data"


def emit(file, columns, rows):
    with (result / file).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


@torch.inference_mode()
def main():
    kind = json.loads((result / "selection.json").read_text(encoding="utf-8"))["model"]
    model, labels, run_id = load_model(kind, torch.device("cpu"))
    names = sorted(labels, key=labels.get)
    ds = data / "dataset"
    val_x = np.load(ds / "X_val.npy", allow_pickle=False)
    val_y = np.load(ds / "y_val.npy", allow_pickle=False)
    val_score = model(torch.from_numpy(val_x)).softmax(1).numpy()
    gate_rows = []
    for threshold in [0.0, 0.35, 0.40, 0.45, 0.50, 0.55]:
        accept = val_score.max(1) >= threshold
        correct = (val_score.argmax(1) == val_y) & accept
        gate_rows.append(
            (threshold, len(val_y), int(accept.sum()), int(correct.sum()), int((~accept).sum()))
        )
    emit(
        "validation_gate.csv",
        ["threshold", "windows", "accepted", "accepted_correct", "held"],
        gate_rows,
    )
    test = data / "test_keypoints"
    out = []
    for path in test_files(test, labels):
        motion = load_raw_keypoints(path)
        x = create_sequences(motion)
        if not len(x):
            continue
        y = model(torch.from_numpy(x)).softmax(1).numpy()
        indices = [
            i
            for i in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)
            if np.isfinite(motion[i : i + SEQ_LENGTH]).all()
        ]
        for i, score in zip(indices, y, strict=True):
            out.append(
                [
                    path.name,
                    i,
                    i + SEQ_LENGTH - 1,
                    path.parent.name,
                    names[int(score.argmax())],
                    float(score.max()),
                    *[float(s) for s in score],
                ]
            )
    emit("test_windows.csv", ["file", "start", "end", "truth", "pred", "confidence", *names], out)
    print("검증 임계값 결과", gate_rows, "테스트 구간", len(out))
    byname = {}
    for a, i, j, b, c, *_ in out:
        byname.setdefault(a, []).append(c)
    for a, b in byname.items():
        print(a, b)


if __name__ == "__main__":
    main()

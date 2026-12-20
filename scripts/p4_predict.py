"""학습·검증에 쓰지 않은 손 모양 에어드럼 영상만 최종 평가한다."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .p2_create_dataset import create_sequences, load_raw_keypoints
else:
    from p2_create_dataset import create_sequences, load_raw_keypoints
if __package__:
    from .p3_train_mlp import (
        FEATURES,
        MODEL_DIR,
        MODELS,
        ROOT,
        SEQ_LENGTH,
        feature_info,
        read_labels,
        video_report,
    )
else:
    from p3_train_mlp import (
        FEATURES,
        MODEL_DIR,
        MODELS,
        ROOT,
        SEQ_LENGTH,
        feature_info,
        read_labels,
        video_report,
    )


def test_files(test_dir, labels):
    """p1에서 다시 추출한 경우 이번에 생성한 파일만 읽는다."""
    index = test_dir / "index.json"
    if not index.is_file():
        return [p for name in labels for p in sorted((test_dir / name).glob("*.npz"))]
    paths = []
    for rel in json.loads(index.read_text(encoding="utf-8-sig")):
        path = Path(rel)
        if (
            len(path.parts) != 2
            or path.parts[0] not in labels
            or path.suffix != ".npz"
            or not (test_dir / path).is_file()
        ):
            raise SystemExit(f"테스트 키포인트 경로 확인 필요: {rel}")
        paths.append(test_dir / path)
    return paths


def load_model(kind, device):
    path = MODEL_DIR / f"best_{kind}.pth"
    if not path.is_file():
        raise SystemExit(f"먼저 python scripts/p3_train_mlp.py --model {kind} 를 실행하세요.")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    labels = read_labels()
    if checkpoint.get("labels") != labels or checkpoint.get("model") != kind:
        raise SystemExit("저장 모델과 현재 라벨 또는 모델 종류가 다릅니다. p3를 다시 실행하세요.")
    if any(checkpoint.get(k) != v for k, v in feature_info(kind).items()):
        raise SystemExit("저장한 모델의 손 좌표 입력 크기가 다릅니다. p3를 다시 실행하세요.")
    model = MODELS[kind](num_classes=len(labels)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, labels, checkpoint["run_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="mean")
    kind = parser.parse_args().model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels, run_id = load_model(kind, device)

    test_dir = ROOT / "data" / "test_keypoints"
    paths = test_files(test_dir, labels)
    # GitHub에서 키포인트만 받아 재실행해도 같은 원본이 훈련·검증에 섞이지 않는지 확인한다.
    hashes = ROOT / "data" / "dataset" / "video_hashes.json"
    known = json.loads(hashes.read_text(encoding="utf-8")) if hashes.is_file() else {}
    sources, targets, probabilities = [], [], []
    excluded = []
    with torch.no_grad():
        for name, target in labels.items():
            files = [p for p in paths if p.parent.name == name]
            if not files:
                print(f"주의: {name} 테스트 영상이 없습니다.")
            for path in files:
                source = path.relative_to(test_dir).as_posix()
                with np.load(path, allow_pickle=False) as item:
                    digest = str(item["sha256"]) if "sha256" in item else ""
                if digest and digest in known:
                    raise SystemExit(f"원본 영상 중복: {known[digest]} / {source}")
                if digest:
                    known[digest] = source
                x = np.asarray(create_sequences(load_raw_keypoints(path)), dtype=np.float32)
                if len(x) == 0:
                    print(f"제외: {source} (유효한 30프레임 구간 없음)")
                    excluded.append(source)
                    continue
                if x.shape[1:] != (SEQ_LENGTH, FEATURES) or not np.isfinite(x).all():
                    raise ValueError(f"손 좌표를 확인하세요: {source} {x.shape}")
                logits = model(torch.from_numpy(x).to(device))
                probabilities.append(logits.softmax(1).cpu().numpy())
                sources.extend([source] * len(x))
                targets.extend([target] * len(x))

    if not probabilities:
        raise SystemExit("유효한 테스트 키포인트가 없습니다. data/test_keypoints 폴더를 확인하세요.")
    out = ROOT / "results" / kind
    out.mkdir(parents=True, exist_ok=True)
    video_report(
        out,
        "test",
        labels,
        sources,
        targets,
        np.concatenate(probabilities),
        dict(model=kind, run_id=run_id, excluded=excluded, **feature_info(kind)),
    )


if __name__ == "__main__":
    main()

"""p3에서 학습한 모델을 p4와 같은 방식으로 읽어 스튜디오에 연결한다."""

import numpy as np
import torch

if __package__:
    from .p3_train_mlp import FEATURES, SEQ_LENGTH
    from .p4_predict import load_model
else:
    from p3_train_mlp import FEATURES, SEQ_LENGTH
    from p4_predict import load_model


def thumb_open(p):
    """손바닥을 기준으로 엄지가 검지 바깥쪽으로 벌어지고 곧게 펴졌는지 확인한다."""
    length = np.linalg.norm
    axis = p[9] - p[0]
    across = p[5] - p[17]
    width = length(across)
    if min(width, length(axis)) < 1e-5:
        return False
    axis = axis / length(axis)
    # 검지 방향을 양의 축으로 잡아 양손과 좌우 반전, 화면 기울기에 같은 기준을 쓴다.
    outward = across - np.dot(across, axis) * axis
    bones = length(np.diff(p[1:5], axis=0), axis=1)
    if min(length(outward), bones.min()) < 1e-5:
        return False
    spread = np.dot(p[4] - p[5], outward / length(outward)) / width
    straight = length(p[4] - p[1]) / bones.sum()
    separation = length(p[4] - p[8]) / width
    return bool(spread > 0.20 and straight > 0.84 and separation > 0.55)


def hand_shape(p, snare_l=False):
    """각 손가락이 손목에서 바깥으로 얼마나 뻗었는지 3차원 길이 비율로 확인한다.

    기본 연주에서는 엄지와 검지만 펴는 스네어를 사용한다.
    비교용 브이 모드에서는 기존 네 손가락 판정을 그대로 사용한다.
    """
    if p is None or p.shape != (21, 3) or not np.isfinite(p).all():
        return None
    fingers = p[5:].reshape(4, 4, 3)
    bones = np.linalg.norm(np.diff(fingers, axis=1), axis=2)
    if bones.min() < 1e-5:
        return None
    radius = np.linalg.norm(fingers - p[0], axis=2)
    reach = (radius[:, 3] - radius[:, 1]) / bones.sum(axis=1)
    front, back = reach[:2], reach[2:]
    if reach.max() < 0.04 and reach.mean() < -0.10:
        return "KICK"
    if snare_l:
        # 검지는 펴고 중지, 약지, 소지는 접는다. 검지만 편 동작과 기존 브이는 제외한다.
        if reach[0] > 0.20 and reach[1:].max() < 0.12 and thumb_open(p):
            return "SNARE"
    elif front.min() > 0.10 and back.max() < 0.26 and front.mean() - back.mean() > 0.13:
        return "SNARE"
    if back.min() > 0.33 and front.min() > 0.10:
        return "CYMBAL"
    return None


class LiveModel:
    """각 손의 프레임은 HandPlayer가 나누어 보관하고 가중치만 공유한다."""

    def __init__(self, kind, threshold=0.35):
        self.kind = kind
        self.responsive = kind == "live"
        self.snare_l = self.responsive
        # 거리 모델의 입력층은 63차원이다. 시간축 평균은 한 프레임에도 정의된다.
        # 학습·보고서용 30프레임 추론은 그대로 두고 연주만 단일 프레임에서 평가한다.
        self.checkpoint = "geom" if self.responsive else kind
        self.threshold = threshold
        # 작은 네트워크를 매 프레임 한 번씩 호출한다. 웹캠 연주는 CPU만 사용한다.
        self.network, labels, self.run_id = load_model(self.checkpoint, torch.device("cpu"))
        self.classes = sorted(labels, key=labels.get)

    def predict(self, points, frames):
        """기존 예측 인터페이스. 확률 기준을 통과한 후보와 최고 확률을 반환한다."""
        _, confidence, label = self.predict_details(points, frames)
        return label, confidence

    @torch.inference_mode()
    def predict_details(self, points, frames):
        """한 번의 추론으로 원예측, 최고 softmax 확률, 임계값 통과 후보를 구한다.

        입력이 부족하면 (None, 0.0, None)을 반환한다. 각 손의 출력은 호출한 쪽에서 관리한다.
        """
        if points is None or points.shape != (21, 3) or not np.isfinite(points).all():
            frames.clear()
            return None, 0.0, None
        if self.responsive:
            values = torch.from_numpy(np.asarray(points, dtype=np.float32)).reshape(1, 1, FEATURES)
        else:
            frames.append(points.reshape(FEATURES).copy())
            if len(frames) < SEQ_LENGTH:
                return None, 0.0, None
            values = torch.from_numpy(np.stack(frames).astype(np.float32, copy=False)).unsqueeze(0)
        scores = self.network(values).softmax(dim=1)[0]
        score, index = scores.max(dim=0)
        confidence = score.item()
        if not np.isfinite(confidence):
            frames.clear()
            return None, 0.0, None
        raw = self.classes[index.item()]
        if not self.responsive:
            return raw, confidence, raw if confidence >= self.threshold else None

        # 실시간 모드는 손마다 직전 후보만 참조한다. 이전 악기의 표가 섞이지 않는다.
        shape = hand_shape(points, self.snare_l)
        # 새 스네어는 학습하지 않은 모양이므로 명시적인 3D 규칙으로만 선택한다.
        # raw와 confidence는 실험 기록을 위해 모델이 실제로 낸 값 그대로 반환한다.
        custom_snare = self.snare_l and shape == "SNARE"
        if not custom_snare and (shape != raw or confidence < self.threshold):
            frames.clear()
            return raw, confidence, None
        if frames and frames[-1] != shape:
            frames.clear()
        frames.append(shape)
        return raw, confidence, shape if len(frames) >= 2 else None

    @torch.inference_mode()
    def check(self):
        length = 1 if self.responsive else SEQ_LENGTH
        scores = self.network(torch.zeros((1, length, FEATURES)))
        if scores.shape != (1, 3) or not torch.isfinite(scores).all():
            raise RuntimeError("모델의 출력 크기나 값을 확인해 주세요.")
        print(f"[OK] {self.kind} 입력 (1, {length}, 63) / 출력 (1, 3) / {self.run_id}")

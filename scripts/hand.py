"""한 손의 MediaPipe 3D 좌표를 오프라인 학습과 실시간 연주에서 같은 방식으로 처리한다."""

import numpy as np


def normalize(xyz):
    # 손목(0)을 원점으로, 손목~중지 뿌리(9) 길이를 1로 만든다.
    points = np.asarray(xyz, dtype=np.float32)
    local = points - points[..., :1, :]
    length = np.linalg.norm(local[..., 9, :], axis=-1)
    return local / np.where(length > 1e-5, length, np.nan)[..., None, None]


def tracker(max_num_hands=1):
    import mediapipe as mp

    return mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=max_num_hands,
        model_complexity=1,
        min_detection_confidence=0.48,
        min_tracking_confidence=0.5,
    )


def detect(frame, hands):
    import cv2

    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not result.multi_hand_world_landmarks or not result.multi_hand_landmarks:
        return None, None
    xyz = np.array(
        [(lm.x, -lm.y, lm.z) for lm in result.multi_hand_world_landmarks[0].landmark], dtype=np.float32
    )
    if xyz.shape != (21, 3) or not np.isfinite(normalize(xyz)).all():
        return None, None
    return xyz, result.multi_hand_landmarks[0]

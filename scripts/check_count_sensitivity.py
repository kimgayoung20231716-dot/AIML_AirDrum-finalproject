"""검지만 먼저 보인 프레임 수에 따라 COUNT가 처음 울린 악기를 감도별로 확인한다 (보고서 19쪽 표).

python scripts/check_count_sensitivity.py
30fps 모의 입력: 주먹 4프레임 → 검지만(1개) 0~4프레임 → 검지·중지(2개) 12프레임.
"""

import numpy as np

if __package__:
    from .finger_count import FingerCounter, finger_pattern
else:
    from finger_count import FingerCounter, finger_pattern

FPS = 30
BASES = np.array([[-0.3, 1.0, 0], [-0.1, 1.05, 0], [0.1, 1.0, 0], [0.3, 0.9, 0]], np.float32)


def hand(pattern):
    """검지~소지 순서의 '1'(펴짐)/'0'(접힘) 문자열로 손 관절 21개를 만든다."""
    pts = np.zeros((21, 3), np.float32)
    pts[1:5] = [[-0.3 - 0.1 * i, 0.2 * i, 0] for i in range(1, 5)]  # 엄지 (판정에 쓰지 않음)
    for f, up in enumerate(pattern):
        base = BASES[f]
        if up == "1":
            joints = [base + [0, 0.4 * k, 0] for k in range(4)]
        else:
            joints = [base, base + [0, 0.3, 0.1], base + [0, 0.15, 0.35], base + [0, -0.05, 0.3]]
        pts[5 + 4 * f : 9 + 4 * f] = joints
    return pts


def first_note(level, lead):
    counter = FingerCounter()
    seq = [hand("0000")] * 4 + [hand("1000")] * lead + [hand("1100")] * 12
    for i, p in enumerate(seq):
        note = counter.step(i / FPS, p, level)
        if note:
            return note
    return None


def main():
    assert finger_pattern(hand("0000")) == "0000" and finger_pattern(hand("1100")) == "1100"
    print("감도 | 검지만 먼저 보인 프레임 0 1 2 3 4")
    for level in (3, 4, 5):
        notes = [first_note(level, k) for k in range(5)]
        delay = int(FingerCounter.DELAY[level - 1] * 1000)
        print(f"감도 {level} · {delay}ms |", " ".join(n or "-" for n in notes))


if __name__ == "__main__":
    main()

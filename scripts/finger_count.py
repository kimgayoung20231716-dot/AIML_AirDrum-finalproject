"""검지부터 순서대로 1·2·3개를 펼칠 때 한 번만 타격한다. 각 손은 독립적인 대기 상태를 가진다."""
import math
import numpy as np

NOTES = {1: "KICK", 2: "SNARE", 3: "CYMBAL"}
PATTERNS = {"0000": 0, "1000": 1, "1100": 2, "1110": 3, "1111": 4}


def finger_pattern(points):
    """검지·중지·약지·소지 순서. 1은 펴짐, 0은 접힘, ?는 보류. 엄지는 제외한다."""
    if points is None or points.shape != (21, 3) or not np.isfinite(points).all():
        return None
    # 손목 기준 3차원 거리의 비율이므로 화면에 대한 손의 방향이나 크기에 무관하다.
    fingers = (points[5:] - points[0]).reshape(4, 4, 3)
    length = np.linalg.norm
    bones = length(np.diff(fingers, axis=1), axis=2)
    if bones.min() < 1e-6:
        return None
    total = bones.sum(axis=1)
    reach = (length(fingers[:, 3], axis=1) - length(fingers[:, 1], axis=1)) / total
    straight = length(fingers[:, 3] - fingers[:, 0], axis=1) / total
    opened = (reach > 0.22) & (straight > 0.80)
    closed = (reach < 0.15) & (straight < 0.90)
    # 중지가 애매하게 굽은 V를 검지 단독으로 잘못 읽지 않는다.
    closed[1] &= reach[1] < 0.02
    return "".join("1" if up else "0" if down else "?" for up, down in zip(opened, closed))


class FingerCounter:
    # 가장 빠른 설정에서도 같은 모양이 보인 서로 다른 두 프레임이 필요하다.
    DELAY = (0.125, 0.095, 0.070, 0.045, 0.025)

    def __init__(self):
        self.last_hit = -math.inf
        self.reset()

    def reset(self):
        self.armed = False
        self.pattern = None
        self.last_seen = -math.inf
        self.last_note = None
        self.state = "WAIT"
        self.clear_candidate()

    def clear_candidate(self):
        self.candidate = None
        self.votes = 0
        self.since = None

    @property
    def pending(self):
        return self.armed and self.candidate in NOTES and self.votes > 0

    def step(self, now, points, level=4, interval=0.07):
        if points is None:
            # 손이 사라질 때는 새 음을 내거나 주먹으로 돌아왔다고 간주하지 않는다.
            self.pattern = None
            self.clear_candidate()
            if now - self.last_seen > 0.14:
                self.reset()
            return None
        if not 0 < now - self.last_seen <= 0.20:
            self.reset()
        self.last_seen = now
        self.pattern = finger_pattern(points)
        count = PATTERNS.get(self.pattern)
        if count is None:
            self.clear_candidate()
            self.state = "UNCLEAR" if self.armed else "WAIT"
            return None
        if count != self.candidate:
            self.candidate = count
            self.since = now
            self.votes = 0
        self.votes += 1
        if count == 0:
            # 두 프레임의 주먹이 확인되어야 손가락을 다시 펼칠 수 있다.
            if self.votes >= 2 and now - self.since >= 0.013:
                self.armed = True
                self.state = "READY"
                self.last_note = None
            else:
                self.state = "FIST"
            return None
        if count == 4:
            # 완전히 편 손을 접으며 우연히 3개, 2개를 지나는 것도 막는다.
            if self.votes >= 2:
                self.armed = False
            self.state = "OPEN"
            return None
        if not self.armed:
            self.state = "WAIT"
            return None
        self.state = "PENDING"
        if self.votes < 2 or now - self.since + 1e-8 < self.DELAY[level-1]:
            return None
        self.armed = False
        self.state = "WAIT"
        if now - self.last_hit < interval:
            return None
        self.last_hit = now
        self.last_note = NOTES[count]
        self.state = "HIT"
        return self.last_note

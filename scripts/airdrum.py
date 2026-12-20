"""AirDrum Studio 2.1 | 관절 표시, 양손 타격, 악기별 동시 재생.

python scripts/airdrum.py                손가락 1·2·3개로 양손 연주 (기본)
python scripts/airdrum.py --mode live    이전 손목 연주 (거리 MLP + 손가락 검증)
python scripts/airdrum.py --mode mean    보고서의 30프레임 평균 MLP로 연주
python scripts/airdrum.py --no-camera    웹캠 없이 키보드·마우스로 연주
python scripts/airdrum.py --mode fast    규칙 기반 모드로 연주
python scripts/airdrum.py --check        카메라를 열지 않고 기능 점검
"""

import argparse
import ast
import json
import math
import os
import subprocess
import sys
import threading
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path
from time import monotonic

import numpy as np

if __package__:
    from .finger_count import FingerCounter
    from .hand import normalize
    from .hand import tracker as hand_tracker
else:
    from finger_count import FingerCounter
    from hand import normalize
    from hand import tracker as hand_tracker


# 초기값입니다. 연주 시 프로젝트 루트의 settings.txt를 우선 읽습니다.
SENSITIVITY = 4  # 1~5. COUNT는 숫자가 높을수록 빨리 확정합니다.
MIN_INTERVAL = 0.07  # 한 손의 타격 사이 최소 시간(초). 0.07이면 더 빠른 연타를 허용합니다.
SYNC_MS = (
    50  # 양손 기본 허용 시차(ms). 반대쪽 손이 움직이면 최대 25ms 추가. 0이면 같은 프레임만 묶습니다.
)
VOLUME = 0.8  # 전체 음량. 0.0은 무음, 1.0은 최대입니다.

# 아래 SIGN_MAP은 --mode fast 전용입니다. COUNT 연주 규칙은 scripts/finger_count.py에 있습니다.
# 검지·중지·약지·새끼손가락 순서입니다. 편 손가락은 1, 접은 손가락은 0입니다.
# 예를 들어 검지만 펴서 스네어를 치려면 "1100"을 "1000"으로 고칩니다.
SIGN_MAP = {
    "0000": "KICK",  # 주먹
    "1100": "SNARE",  # 브이
    "1111": "CYMBAL",  # 펼친 손
}
USE_SAVED_SIGNS = False  # 기존에 등록한 개인 사인이 있으면 우선 적용. SIGN_MAP을 쓰려면 False.

# CAMERA는 settings.txt에서 수정한 뒤 앱을 다시 실행하세요. MODE는 --mode 옵션으로 지정합니다.
CAMERA = 0  # 기본 웹캠은 0. 보조 웹캠은 1 또는 2
MODE = "count"  # 주먹에서 손가락을 펼치는 연주. --mode live는 이전 손목 연주.
# ── 직접 수정할 설정 끝 ────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "assets"
FILE = ROOT / "settings.txt"
KEYS = ("KICK", "SNARE", "CYMBAL")
SIDES = ("LEFT", "RIGHT")  # 좌우 반전된 화면 기준. 인식된 순서가 바뀌어도 유지합니다.
PAIR = {"LEFT": "KICK", "RIGHT": "SNARE"}  # M 키로 고정할 때만 사용
PRESS = (0.80, 0.66, 0.51, 0.37, 0.30)
EDITABLE = ("SENSITIVITY", "MIN_INTERVAL", "SYNC_MS", "VOLUME", "SIGN_MAP", "USE_SAVED_SIGNS")


def validate(values):
    if type(values["SENSITIVITY"]) is not int or not 1 <= values["SENSITIVITY"] <= 5:
        raise ValueError("SENSITIVITY에는 1~5 사이의 정수를 넣어 주세요.")
    for k, lo, hi in [("MIN_INTERVAL", 0.02, 2.0), ("VOLUME", 0.0, 1.0)]:
        if type(values[k]) not in (int, float) or not lo <= values[k] <= hi:
            raise ValueError(f"{k} 값은 {lo}부터 {hi}까지 가능합니다.")
    if type(values["SYNC_MS"]) is not int or not 0 <= values["SYNC_MS"] <= 100:
        raise ValueError("SYNC_MS는 0~100 사이의 정수(밀리초)로 설정해 주세요.")
    if type(values["USE_SAVED_SIGNS"]) is not bool:
        raise ValueError("USE_SAVED_SIGNS에는 True 또는 False만 쓸 수 있습니다.")
    mapping = values["SIGN_MAP"]
    if (
        not isinstance(mapping, dict)
        or len(mapping) != 3
        or any(not isinstance(k, str) or len(k) != 4 or set(k) - set("01") for k in mapping)
        or any(v not in KEYS for v in mapping.values())
        or set(mapping.values()) != set(KEYS)
    ):
        raise ValueError(
            "SIGN_MAP에 서로 다른 네 자리 손 모양 3개와 KICK, SNARE, CYMBAL을 하나씩 적어 주세요."
        )


def reload_settings(file=FILE):
    """실행 중에는 설정 상수만 읽는다. 오류가 나면 기존 값이 그대로 유지된다."""
    tree = ast.parse(file.read_text(encoding="utf-8-sig"), filename=str(file))
    changed = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            name = getattr(stmt.targets[0], "id", None)
            if name in EDITABLE or name == "CAMERA":
                changed[name] = ast.literal_eval(stmt.value)
    missing = set(EDITABLE) - set(changed)
    if missing:
        raise ValueError("설정이 빠졌습니다. " + ", ".join(sorted(missing)))
    validate(changed)
    if "CAMERA" in changed and (type(changed["CAMERA"]) is not int or not 0 <= changed["CAMERA"] <= 63):
        raise ValueError("CAMERA에 0부터 63까지의 숫자를 입력하세요.")
    globals().update(changed)


def open_source(path=FILE):
    if os.name == "nt":
        subprocess.Popen([str(Path(os.environ["SystemRoot"]) / "System32" / "notepad.exe"), str(path)])
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def sign_hint():
    names = {"0000": "Fist", "1100": "V", "1111": "Palm", "1000": "Index"}
    return "    ".join(names.get(k, k) + ": " + v.lower() for k, v in SIGN_MAP.items())


# ── 2. 손 모양 인식 ──────────────────────────────────────────────


def tracker():
    return hand_tracker(max_num_hands=2)


def solo_slot(x, players):
    """한 손만 보이면 중앙선 부근에서 같은 손의 보정과 판정 이력을 유지한다."""
    if abs(x - 0.5) <= 0.05:
        previous = [side for side, h in players.items() if h.direction is not None]
        calibrated = [side for side, h in players.items() if h.tap.axis or h.neutral]
        if len(calibrated) == 1:
            return calibrated[0]
        if len(previous) == 1:
            return previous[0]
    return "LEFT" if x < 0.5 else "RIGHT"


def detect(frame, hands, players=None):
    """분류 모델 입력은 기존 카메라 좌표 그대로 두고, 슬롯만 미러 화면에 맞춘다."""
    import cv2

    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    found = {}
    marks = []
    palms = []
    conflict = False
    for world, screen in zip(
        result.multi_hand_world_landmarks or (), result.multi_hand_landmarks or ()
    ):
        xyz = np.asarray([(lm.x, -lm.y, lm.z) for lm in world.landmark], dtype=np.float32)
        if xyz.shape != (21, 3) or len(screen.landmark) != 21 or not np.isfinite(normalize(xyz)).all():
            continue
        x = 1.0 - sum(screen.landmark[i].x for i in (0, 5, 9, 13, 17)) / 5
        if not math.isfinite(x) or not all(
            math.isfinite(p.x) and math.isfinite(p.y) for p in screen.landmark
        ):
            continue
        marks.append(screen)
        palms.append((x, xyz))
    if len(palms) == 1 and players is not None:
        x, xyz = palms[0]
        return {solo_slot(x, players): xyz}, marks, False
    # Close to center, accept two clearly separated palms when they lie on
    # distinct sides. Keep the exclusion zone for a single ambiguous hand.
    xs = sorted(x for x, _ in palms)
    separated = len(xs) == 2 and xs[0] < 0.49 and xs[1] > 0.51 and xs[1] - xs[0] > 0.13
    for x, xyz in palms:
        if not separated and abs(x - 0.5) < 0.025:
            conflict = True
            continue
        side = "LEFT" if x < 0.5 else "RIGHT"
        if side in found:
            conflict = True
            found.pop(side)
        else:
            found[side] = xyz
    return found, marks, conflict


def uses_v_and_palm():
    # 사용자가 사인을 바꾸면 새 매핑이 우선이다.
    return SIGN_MAP.get("1100") == "SNARE" and SIGN_MAP.get("1111") == "CYMBAL"


def finger_extension(base, pip, tip):
    """손끝 쪽 두 마디가 손바닥에서 뻗은 방향과 첫 마디를 얼마나 따라가는지 비교한다."""
    # 손목은 정규화 후 원점이다. 카메라의 위아래 방향 대신 각 손가락 내부의 각도를 쓴다.
    distal = tip - pip
    first = pip - base
    lengths = (np.linalg.norm(base), np.linalg.norm(first), np.linalg.norm(distal))
    if min(lengths) < 1e-5:
        return None
    outward = np.dot(base, distal) / (lengths[0] * lengths[2])
    aligned = np.dot(first, distal) / (lengths[1] * lengths[2])
    return float(0.5 * (outward + aligned))


def default_sign(p):
    """약지와 소지를 덜 접은 브이를 네 손가락이 열린 심벌로 확정하기 전에 구별한다."""
    states = []
    fingers = []
    for i in (5, 9, 13, 17):
        base, pip, _dip, tip = p[i : i + 4]
        length = float(np.linalg.norm(np.diff(p[i : i + 4], axis=0), axis=1).sum())
        if not math.isfinite(length) or length < 1e-5:
            return None
        straight = np.linalg.norm(tip - base) / length
        reach = np.linalg.norm(tip) - np.linalg.norm(pip)
        fingers.append((straight, reach / length))
        if straight > 0.86 and reach > 0.12:
            states.append("1")
        elif straight < 0.78 or reach < 0.025:
            states.append("0")
        else:
            states.append("?")

    raw = SIGN_MAP.get("".join(states))
    check_palm = raw == "CYMBAL" and uses_v_and_palm()
    if SIGN_MAP.get("1100") != "SNARE" or (raw is not None and not check_palm):
        return raw
    front, back = fingers[:2], fingers[2:]
    two_up = all(s > 0.78 and r > 0.18 for s, r in front)
    if (
        two_up
        and all(s < 0.89 or r < 0.16 for s, r in back)
        and min(r for _, r in front) - max(r for _, r in back) > 0.09
    ):
        return "SNARE"
    if not uses_v_and_palm():
        return raw

    # 1111로 잡혀도 약지와 소지만 상대적으로 구부러졌으면 브이일 수 있다.
    ext = [finger_extension(p[i], p[i + 1], p[i + 3]) for i in (5, 9, 13, 17)]
    if None in ext:
        return None
    index_middle = (ext[0] + ext[1]) * 0.5
    ring_little = (ext[2] + ext[3]) * 0.5
    contrast = index_middle - ring_little
    if (
        two_up
        and min(ext[:2]) > 0.48
        and max(ext[2:]) < 0.94
        and ring_little < 0.85
        and contrast >= 0.14
    ):
        return "SNARE"
    # 애매한 손 모양은 무리하게 심벌로 분류하지 않는다.
    if raw == "CYMBAL" and (min(ext) < 0.68 or contrast > 0.16):
        return None
    if raw is None and set(SIGN_MAP) == {"0000", "1100", "1111"}:
        # Resolve marginal fingertips from 3-D bends and extension, never an
        # unambiguously different finger pattern such as a lone raised index.
        if states.count("0") >= 3 and "1" not in states and max(ext) < 0.44:
            return SIGN_MAP["0000"]
        if (
            states.count("1") >= 3
            and "0" not in states
            and min(ext) > 0.64
            and max(ext) - min(ext) < 0.31
            and min(r for _, r in fingers) > 0.105
        ):
            return "CYMBAL"
    return raw


def signature(p):
    # 손목·손가락 뿌리·손끝 사이 거리. 회전에도 비교적 안정적인 정적 손 모양용.
    q = p[[0, 2, 4, 5, 8, 9, 12, 13, 16, 17, 20]]
    a, b = np.triu_indices(len(q), 1)
    return np.linalg.norm(q[a] - q[b], axis=1)


def distance(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def template_sign(sample, bank):
    scores = sorted((distance(sample, t), label) for label, t in bank.items())
    if len(scores) != 3:
        return None
    (best, label), (second, _), _ = scores
    return label if best < 0.24 and best < 0.8 * second else None


# ── 3. 앞으로 기울일 때만 재생하는 조건 ──────────────────────────────


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    if math.isfinite(n) and n > 1e-6:
        return tuple(x / n for x in v)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def hand_direction(xyz):
    """손목부터 4개 손가락 뿌리의 중심까지. 손 전체의 평행 이동은 이 벡터에서 사라진다."""
    if xyz is None:
        return None
    return unit(
        tuple(sum(float(xyz[i][k]) - float(xyz[0][k]) for i in (5, 9, 13, 17)) / 4 for k in range(3))
    )


def steady_pose(recent):
    if len(recent) < 3:
        return None
    average = unit(tuple(sum(col) / len(recent) for col in zip(*recent)))
    if average is None or any(dot(u, average) < math.cos(math.radians(7)) for u in recent):
        return None
    return average


class Axis:
    """중립에서 '앞'으로 꺾는 방향에만 양의 각도를 부여한다."""

    def __init__(self, neutral, front):
        cosine = max(-1.0, min(1.0, dot(neutral, front)))
        self.span = math.degrees(math.acos(cosine))
        if not 8 <= self.span <= 100:
            raise ValueError("두 자세 차이를 확인하세요. 손목은 편한 범위에서만 움직이세요.")
        self.neutral = neutral
        self.forward = unit(tuple(f - cosine * n for n, f in zip(neutral, front)))

    def angle(self, u):
        # 크기나 절댓값을 쓰면 뒤로 젖힐 때도 값이 커진다. 앞·뒤 부호를 유지한다.
        vertical, forward = dot(u, self.neutral), dot(u, self.forward)
        if vertical < -0.5 or vertical * vertical + forward * forward < 0.5:
            return None
        return math.degrees(math.atan2(forward, vertical))


class ForwardTap:
    """One hit per intentional forward movement. A short discontinuity needs supporting evidence."""

    def __init__(self):
        self.level = SENSITIVITY
        self.axis = None
        self.last_hit = -math.inf
        self.reset()

    def reset(self):
        self.selected = self.challenger = None
        self.votes = 0
        self.last_t = self.label_seen = -math.inf
        self.previous = None
        self.meter = self.peak = 0.0
        self.speed = 0.0
        self.rising = False
        self.pending = None
        self.recovery = None
        self.armed = False
        self.state = "SHOW HAND"

    def calibrate(self, neutral, front):
        self.axis = Axis(neutral, front)
        self.reset()
        self.last_hit = -math.inf

    @property
    def limit(self):
        if not self.axis:
            return PRESS[self.level - 1]
        # A deep calibration should not require a full wrist bend on every note.
        span = self.axis.span
        cap = (32.0, 23.0, 16.0, 11.5, 8.5)[self.level - 1]
        floor = (6.0, 6.0, 5.5, 5.0, 4.5)[self.level - 1]
        return max(floor, min(cap, PRESS[self.level - 1] * span)) / span

    def stable_label(self, t, label, meter, rest, guard):
        if self.selected is None or self.selected == label:
            self.challenger = None
            self.votes = 0
            if label is not None:
                self.label_seen = t
            return label
        if label is None:
            self.challenger = None
            self.votes = 0
            return self.selected if t - self.label_seen <= 0.175 else None
        # Only change instrument on the neutral part of a gesture. An isolated
        # misread on the way into a hit cannot steal the prepared instrument.
        if meter > rest:
            # Two neutral observations plus a measured third on the downstroke.
            if guard and self.challenger == label and self.votes >= 2 and self.armed:
                self.selected = label
                self.challenger = None
                self.votes = 0
                self.label_seen = t
                return label
            if self.armed and t - self.label_seen <= 0.18:
                return self.selected
            return self.selected if t - self.label_seen <= 0.14 else None
        if label != self.challenger:
            self.challenger = label
            self.votes = 0
        self.votes += 1
        needed = 3 if guard and self.selected == "SNARE" and label == "CYMBAL" else 2
        if self.votes < needed:
            return self.selected
        self.challenger = None
        self.votes = 0
        self.label_seen = t
        return label

    def step(self, t, label, u, *, guard_palm=False):
        if self.axis is None or u is None:
            self.reset()
            return None
        angle = self.axis.angle(u)
        if angle is None or not math.isfinite(angle):
            self.reset()
            return None
        if not 0 < t - self.last_t <= 0.18:
            self.reset()
        span = self.axis.span
        hit = self.limit
        rest = min(0.32, 0.64 * hit, hit - 2.0 / span)
        meter = angle / span
        label = self.stable_label(t, label, meter, rest, guard_palm)
        if label is None:
            self.reset()
            self.state = "CHOOSE SIGN"
            return None
        if self.selected != label:
            self.reset()
            self.selected = label
            self.label_seen = t
        step_time = t - self.last_t
        self.last_t = t
        prev = self.previous
        self.previous = self.meter = meter
        delta = meter - prev if prev is not None else 0.0
        self.rising = delta * span > 0.75 and meter * span >= 2.0
        speed = max(0.0, delta / max(0.012, step_time))
        # For a fast roll the hand need not return to its original pixel position.
        # Require at least a 5-degree rebound from the preceding peak.
        rearm = rest
        if not self.armed and self.peak > hit:
            rearm = max(rest, min(0.77 * hit, hit - 1.8 / span, self.peak - 5.0 / span))
        confirmed = False
        if self.recovery is not None:
            prior, at, prior_label = self.recovery
            if t - at > 0.105 or label != prior_label or meter <= rest:
                self.recovery = None
            elif prior is None:
                # First observation after loss cannot play a note by itself.
                self.recovery = (meter, t, label)
                self.armed = False
                self.state = "RETURN"
                return None
            else:
                self.recovery = None
                if (meter - prior) * span >= 2.5:
                    self.armed = True
                    confirmed = meter >= hit
                elif (prior - meter) * span >= 3.5 and prior >= hit and meter >= 0.7 * hit:
                    self.armed = confirmed = True
                    speed = prior / max(0.060, step_time)
        if self.pending is not None:
            peak, at, peak_speed = self.pending
            self.pending = None
            # A single bad frame followed immediately by rest is discarded.
            slow_rebound = 0.047 <= t - at <= 0.10 and peak >= 1.35 * hit and meter * span >= 2.35
            if t - at <= 0.115 and ((meter > rest and meter >= 0.70 * hit) or slow_rebound):
                confirmed = True
                speed = max(speed, peak_speed)
        if meter <= rearm and not confirmed:
            self.armed = True
            self.peak = 0.0
            self.state = "BACK" if meter < -0.15 else "READY"
            return None
        if not self.armed:
            self.peak = max(self.peak, meter)
            self.state = "RETURN"
            return None
        self.state = "READY"
        if prev is None or (meter < hit and not confirmed):
            return None
        if not confirmed and prev * span < 1.9:
            # Abrupt jumps at any frame rate need one more measured frame.
            self.pending = (meter, t, speed)
            return None
        self.armed = False
        self.peak = max(meter, prev)
        self.state = "RETURN"
        if t - self.last_hit < MIN_INTERVAL:
            return None
        self.last_hit = t
        self.speed = speed
        self.state = "HIT"
        return label


class HandPlayer:
    def __init__(self, side, responsive=False):
        self.side = side
        self.responsive = responsive
        self.counter = FingerCounter()
        self.tap = ForwardTap()
        self.neutral = None
        self.recent = deque(maxlen=5)
        self.frames = deque(maxlen=2 if responsive else 30)
        self.first_pose = None
        self.seen_at = -math.inf
        self.direction = None
        self.hits = 0
        self.clear_prediction()

    def clear_prediction(self):
        # 모델은 공유하더라도 현재 프레임의 예측은 각 손에서 따로 저장한다.
        self.raw_label = None
        self.confidence = 0.0
        self.below_threshold = False

    def clear_motion(self):
        self.counter.reset()
        self.tap.reset()
        self.frames.clear()
        self.first_pose = None
        self.clear_prediction()
        self.recent.clear()
        self.direction = None
        self.seen_at = -math.inf

    def recalibrate(self):
        self.clear_motion()
        self.tap.axis = self.neutral = None
        self.tap.last_hit = -math.inf

    def observe(self, now, direction):
        gap = now - self.seen_at
        self.clear_prediction()
        if direction is None:
            self.first_pose = None
            self.frames.clear()  # 손을 놓쳤을 때 이전 악기의 판정 이력을 폐기
            # No synthesized coordinates or sound on a missing frame.
            self.direction = None
            if gap > 0.125:
                self.clear_motion()
            elif self.tap.armed and self.tap.selected and self.tap.axis:
                supported = self.tap.rising and self.tap.meter * self.tap.axis.span >= 3.5
                if not supported and self.tap.pending is None:
                    if self.tap.recovery is None:
                        self.tap.recovery = (None, now, self.tap.selected)
            elif self.tap.recovery is None:
                self.tap.reset()
                self.frames.clear()
            return
        # Short gaps may bridge only an already observed rising motion.
        if not 0 < gap <= (0.145 if self.direction is None else 0.18):
            self.clear_motion()
        self.seen_at = now
        self.direction = direction
        self.recent.append(direction)

    def set_neutral(self, pose):
        self.recalibrate()
        self.neutral = pose

    def set_forward(self, pose):
        self.tap.calibrate(self.neutral, pose)
        self.neutral = None
        self.clear_motion()
        self.tap.state = "RETURN"

    def play(self, now, xyz, lock, model, bank):
        if self.direction is None or self.tap.axis is None:
            return None
        if lock:
            label = PAIR[self.side] if lock == "PAIR" else lock
        else:
            p = normalize(xyz)
            if model:
                self.raw_label, self.confidence, label = model.predict_details(p, self.frames)
                self.below_threshold = self.raw_label is not None and self.confidence < model.threshold
                if model.responsive and label is None:
                    # 새 모양이 한 번이라도 보이거나 판정이 애매하면 직전 음을 즉시 해제한다.
                    # 기존 stable_label의 약 0.18초 유예가 새 주먹에 이전 심벌을 씌우지 않게 한다.
                    self.tap.reset()
                    self.tap.state = "CONFIRM" if self.frames else "CHOOSE SIGN"
                    self.first_pose = (now, self.direction) if self.frames else None
                    return None
                if model.responsive and self.first_pose is not None:
                    # 첫 관측이 중립이었으면 그 순간부터의 전진도 살린다.
                    # 두 번째 관측으로 모양이 확정될 때만 재생 없이 첫 자세를 등록한다.
                    t0, pose = self.first_pose
                    self.first_pose = None
                    self.tap.step(t0, label, pose)
            else:
                label = template_sign(signature(p), bank) if bank else default_sign(p)
        guard = not lock and model is None and not bank and uses_v_and_palm()
        hit = self.tap.step(now, label, self.direction, guard_palm=guard)
        if hit:
            self.hits += 1
        return hit

    def status(self, now):
        if self.direction is None:
            return "SHOW HAND"
        if self.tap.axis is None:
            return "TILT FORWARD" if self.neutral is not None else "STRAIGHT"
        if self.frames and len(self.frames) < self.frames.maxlen and not self.responsive:
            return f"READING {len(self.frames)}/{self.frames.maxlen}"
        if self.tap.selected and now - self.tap.last_hit < 0.10:
            return "HIT"
        return self.tap.state


class TwoHandSetup:
    """Space만 누르고 키보드에서 양손을 떼어 보정한다. 두 자세 사이에는 타격을 막는다."""

    def __init__(self, players):
        self.players = players
        self.reset()

    def drop_hold(self):
        self.since = None
        self.reference = None
        self.last_update = None
        self.valid = deque(maxlen=12)

    def reset(self, start=False):
        for hand in self.players.values():
            hand.recalibrate()
        self.phase = 1 if start else 0
        self.drop_hold()

    def update(self, now):
        if not self.phase:
            return ""
        action = "1 / 2    STRAIGHT" if self.phase == 1 else "2 / 2    TILT FORWARD"
        poses = {s: steady_pose(hand.recent) for s, hand in self.players.items()}
        gap = now - self.last_update if self.last_update is not None else 0.0
        self.last_update = now
        if any(hand.direction is None for hand in self.players.values()):
            if self.since is not None and all(
                now - hand.seen_at <= 0.125 for hand in self.players.values()
            ):
                self.since += max(0.0, gap)
            else:
                self.drop_hold()
            return action + "    /    Show one hand on each side"
        if any(pose is None for pose in poses.values()):
            # 양손 중 한쪽의 순간적인 추정 흔들림은 허용한다. 큰 움직임이나 추적 중단은 다시 센다.
            if self.since is not None and any(
                len(hand.recent) < 3
                or dot(self.reference[s], hand.direction) < math.cos(math.radians(10))
                for s, hand in self.players.items()
            ):
                self.drop_hold()
            return action + "    /    Hold both wrists still"
        if self.phase == 2:
            # MediaPipe에서 카메라 쪽은 -z. 뒤로 젖힌 자세를 앞 방향으로 자동 저장하지 않는다.
            waiting = []
            for side, hand in self.players.items():
                pose = poses[side]
                try:
                    Axis(hand.neutral, pose)
                except ValueError:
                    waiting.append(side)
                else:
                    if pose[2] >= hand.neutral[2] - 0.06:
                        waiting.append(side)
            if waiting:
                self.drop_hold()
                who = "both wrists" if len(waiting) == 2 else "your " + waiting[0] + " wrist"
                return action + "    /    Tilt " + who + " toward the camera"
        if self.since is None or any(
            dot(self.reference[s], poses[s]) < math.cos(math.radians(8)) for s in SIDES
        ):
            self.since, self.reference = now, poses
            self.valid.clear()
        self.valid.append(poses)
        remaining = 1.0 - (now - self.since)
        if remaining > 0:
            return f"{action}    /    Hold still for {max(0.1, remaining):.1f}s"
        # Use several measured poses so one noisy final reading cannot set the reference.
        poses = {
            s: unit(tuple(float(np.median([sample[s][k] for sample in self.valid])) for k in range(3)))
            for s in SIDES
        }
        if self.phase == 2:
            try:
                for side, h in self.players.items():
                    Axis(h.neutral, poses[side])
            except ValueError:
                self.drop_hold()
                return action + "    /    Tilt both wrists toward the camera"
        self.drop_hold()
        if self.phase == 1:
            for side, hand in self.players.items():
                hand.set_neutral(poses[side])
            self.phase = 2
            return "2 / 2    TILT FORWARD    /    Tilt both wrists toward the camera"
        for side, hand in self.players.items():
            hand.set_forward(poses[side])
        self.phase = 0
        return "SAVED    /    Return both wrists to neutral to play"

    def manual(self, key):
        if self.phase:
            return "Auto setup running. R cancels it."
        visible = [hand for hand in self.players.values() if hand.direction is not None]
        if len(visible) != 1:
            return "Show just one hand for U / D. For two hands press SPACE."
        hand = visible[0]
        pose = steady_pose(hand.recent)
        if pose is None:
            return "Hold still on one side for half a second, then try again."
        if key == "u":
            hand.set_neutral(pose)
            return hand.side + "    /    Tilt toward the camera, hold, then press D."
        if hand.neutral is None:
            return hand.side + "    /    Press U with your wrist straight first."
        try:
            hand.set_forward(pose)
        except ValueError:
            return "Hold a distinct forward tilt and retry D."
        return hand.side + " saved. Return to neutral to play."


def self_test():
    def direction(deg):
        a = math.radians(deg)
        return (0, math.cos(a), -math.sin(a))

    rest = [0] * 7
    back = [-7, -16, -25, -18, -4, 0, 0]
    front = [6, 16, 24, 19, 8, 1, 0]
    trials = [
        ("뒤로 젖혔다 중립으로 10번", rest + back * 10, 0),
        ("앞으로 2연타", rest + front * 2, 2),
        ("앞으로 10연타", rest + front * 10, 10),
        ("뒤-앞-뒤-앞", rest + back + front + back + front, 2),
        ("앞으로 꺾고 계속 정지", rest + [7, 16] + [24] * 50, 1),
        ("앞으로 꺾은 채 나타남", [24] * 14 + rest, 0),
        ("추적 중단 후 앞에서 재등장", rest + [None] + [24] * 6 + rest, 0),
        ("중립에서 미세 떨림", [-2, 3, 0, 2] * 20, 0),
        ("한 프레임 오류", rest + [27] + rest, 0),
    ]
    for title, angles, want in trials:
        for sign in (1, -1):
            gate = ForwardTap()
            gate.level = 3
            gate.calibrate(direction(8), direction(8 + 24 * sign))
            got = sum(
                gate.step(i / 30, "KICK", None if a is None else direction(8 + a * sign)) == "KICK"
                for i, a in enumerate(angles)
            )
            if got != want:
                raise RuntimeError(f"{title} 예상 {want}, 관측 {got}")
        print(f"[OK] {title} = {got}회")
    players = {s: HandPlayer(s) for s in SIDES}
    setup = TwoHandSetup(players)
    setup.reset(start=True)

    def feed(i, left, right):
        now = i / 30
        for side, deg in zip(SIDES, (left, right)):
            players[side].observe(now, None if deg is None else direction(deg))
        if setup.phase:
            setup.update(now)
            return []
        return [note for hand in players.values() if (note := hand.play(now, None, "PAIR", None, {}))]

    for i in range(120):
        feed(i, 0 if i < 60 else -24, 0 if i < 60 else -24)
    if setup.phase != 2:
        raise RuntimeError("뒤쪽 자세가 앞쪽으로 저장됐습니다.")
    for i in range(120, 180):
        feed(i, 24, 24)
    if setup.phase or any(not h.tap.axis for h in players.values()):
        raise RuntimeError("양손 자동 보정 실패")
    trials = [(0, 0)] * 8 + list(zip(front, front)) + list(zip(back, front))
    trials += [(a, None) for a in front] + [(0, 24)] * 7
    result = [hits for i, (l, r) in enumerate(trials, 180) if (hits := feed(i, l, r))]
    if result != [["KICK", "SNARE"], ["SNARE"], ["KICK"]]:
        raise RuntimeError(f"양손 독립 타격 오류 {result}")
    setup.reset()
    if any(h.tap.axis is not None or h.tap.armed for h in players.values()):
        raise RuntimeError("양손 초기화 실패")
    print("[OK] 양손 보정, 동시 타격, 한 손 추적 중단, 뒤로 젖힘, 초기화")
    gate = ForwardTap()
    gate.calibrate(direction(0), direction(24))
    detected = []
    for i, deg in enumerate([0, 0, 0, 6, 21, 23, 7, 0]):
        # 타격선 통과 순간에만 잠깐 주먹으로 오인한 상황
        result = gate.step(i / 30, "KICK" if i == 4 else "SNARE", direction(deg))
        if result:
            detected.append(result)
    if detected != ["SNARE"]:
        raise RuntimeError(f"스네어 유지 실패 {detected}")
    print("[OK] 타격 순간 한 프레임 오인식 시 스네어 유지")
    gate.reset()
    for i, label in enumerate(["SNARE", "CYMBAL", "CYMBAL", "SNARE", "CYMBAL", "CYMBAL", "CYMBAL"]):
        gate.step(i / 30, label, direction(0), guard_palm=True)
        if gate.selected != ("CYMBAL" if i == 6 else "SNARE"):
            raise RuntimeError("브이에서 펼친 손으로 전환하는 조건을 확인하세요.")
    print("[OK] 일시적인 심벌 오인식 차단 및 중립에서 펼친 손 3프레임 확인")
    print("가상 움직임으로 확인한 재생 신호 횟수입니다. 실제 카메라 측정치는 별도입니다.")


# ── 4. 드럼 소리 합성 및 재생 ────────────────────────────────────────


class DuoSync:
    """양쪽에서 실제로 들어온 타격만 묶는다. 카메라가 멈춰도 단타는 제때 재생한다."""

    def __init__(self, kit):
        self.kit = kit
        self.lock = threading.Lock()
        self.waiting = None
        self.timer = None

    def _expire(self, strike):
        # 이미 짝을 찾은 타이머가 뒤늦게 깨어나도 다음 타격은 건드리지 않는다.
        with self.lock:
            if self.waiting is strike:
                self.waiting = self.timer = None
                self.kit.play_many([strike["instrument"]], [strike.get("velocity", 0.82)])

    def _take(self):
        strike = self.waiting
        if self.timer is not None:
            self.timer.cancel()
        self.waiting = self.timer = None
        return strike

    def flush(self):
        with self.lock:
            strike = self._take()
            if strike is not None:
                self.kit.play_many([strike["instrument"]], [strike.get("velocity", 0.82)])

    @staticmethod
    def window(base, other, responsive=False):
        if not base or other is None or not other.tap.armed or other.tap.axis is None:
            return 0
        tap = other.tap
        if responsive:
            # 대기 중인 반대 손 때문에 한 손 박자를 지연시키지 않는다.
            # 같은 프레임의 타격은 submit에서 바로 섞는다.
            if other.direction is None or tap.recovery is not None:
                return 0
            if tap.pending is None and not (tap.rising and tap.meter >= 0.25 * tap.limit):
                return 0
            return min(100, base + 25)
        # Keep the single-stroke delay unchanged. Add room for another camera
        # frame only when an opposite-hand forward movement is in progress.
        moving = (
            tap.rising
            or tap.pending is not None
            or tap.recovery is not None
            or tap.meter >= 0.34 * tap.limit
        )
        return min(100, base + 25) if moving else base

    def submit(self, now, strikes, wait_ms):
        """같은 프레임은 즉시, 가까운 두 프레임은 반대 손일 때만 한 번에 출력한다."""
        with self.lock:
            first = self._take()
            if first is not None:
                if (
                    len(strikes) == 1
                    and first["side"] != strikes[0]["side"]
                    and self.start <= now <= self.deadline
                ):
                    strikes = [first, strikes[0]]
                else:
                    self.kit.play_many([first["instrument"]], [first.get("velocity", 0.82)])
            if len(strikes) == 2:
                pair_ms = max(a["ms"] for a in strikes)
                strikes = sorted(strikes, key=lambda a: a["side"] != "LEFT")
                for strike in strikes:
                    strike["pair_at_ms"] = pair_ms
                self.kit.play_many(
                    [s["instrument"] for s in strikes], [s.get("velocity", 0.82) for s in strikes]
                )
                return strikes
            if wait_ms <= 0:
                self.kit.play_many([strikes[0]["instrument"]], [strikes[0].get("velocity", 0.82)])
                return None
            self.waiting = strikes[0]
            self.start = now
            self.deadline = now + wait_ms / 1000
            self.timer = threading.Timer(wait_ms / 1000, self._expire, (self.waiting,))
            self.timer.daemon = True
            self.timer.start()
            return None


# ── 5. 기존 과제에서 학습한 모델 사용 (선택) ──────────────────────────────────
def load_predictor(mode, threshold=0.35):
    """빠른 연주에는 거리 모델의 가중치, 실험 모드에는 각 모델의 가중치를 쓴다."""
    if mode in ("count", "fast"):
        return None
    checkpoint = "geom" if mode == "live" else mode
    if not (ROOT / "checkpoints" / f"best_{checkpoint}.pth").is_file():
        raise FileNotFoundError(
            f"학습한 가중치가 없습니다. 먼저 python scripts/p3_train_mlp.py --model {checkpoint} 를 실행하세요."
        )
    if __package__:
        from .live_model import LiveModel
    else:
        from live_model import LiveModel
    return LiveModel(mode, threshold=threshold)


def read_profile():
    path = ROOT / "personal_signs.json"
    if USE_SAVED_SIGNS and path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            bank = {k: np.asarray(v, np.float32) for k, v in raw.items()}
            if set(bank) == set(KEYS) and all(
                a.shape == (55,) and np.isfinite(a).all() for a in bank.values()
            ):
                return bank
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    return {}


# ── 6. 화면과 키보드 조작 ──────────────────────────────────────────


def restore_mix(kit, path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        gains = data.get("gain_db", {})
        if set(gains) == set(KEYS) and all(type(g) is int and -9 <= g <= 6 for g in gains.values()):
            kit.gain_db = gains
        if type(data.get("balance")) is bool:
            kit.balance = data["balance"]
    except (OSError, ValueError, TypeError, AttributeError):
        pass


def save_mix(kit, path):
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(balance=kit.balance, gain_db=kit.gain_db)), encoding="utf-8")
        tmp.replace(path)
    except OSError as error:
        print("Mix settings:", error)


def run_camera(root, args):
    global VOLUME
    import cv2 as cv

    if __package__:
        from .sound import Drums, dynamics
        from .ui import Studio
    else:
        from sound import Drums, dynamics
        from ui import Studio
    from contextlib import ExitStack

    cv.setNumThreads(2)
    title = "AirDrum Studio"
    screen = Studio()
    model = load_predictor(args.mode, getattr(args, "threshold", 0.35))
    bank = {} if model or args.mode == "count" else read_profile()

    counting = args.mode == "count"
    screen.counting = counting
    def source_name():
        if counting:
            return "COUNT"
        if model:
            return {"live": "LIVE MLP", "geom": "DIST MLP", "mean": "MEAN MLP", "mlp": "MLP"}[args.mode]
        return "PERSONAL SIGNS" if bank else "HAND SIGNS"

    responsive = args.mode == "live"
    screen.snare_l = responsive
    players = {s: HandPlayer(s, responsive) for s in SIDES}
    setup = TwoHandSetup(players)
    lock = None
    muted_volume = 0.8
    message = ""
    until = 0.0
    sync_enabled = True
    paused = False

    def counters():
        return dict.fromkeys(KEYS, 0), dict.fromkeys(KEYS, 0.0), [], monotonic()

    hits, flashes, events, begin = counters()
    stack = ExitStack()
    kit = Drums(VOLUME)
    mix_file = root / "mix-2.1.json"
    restore_mix(kit, mix_file)
    screen.mix = kit
    sync = DuoSync(kit)

    def connect():
        device = None
        try:
            device = open_camera(cv, args.camera)
            return device, stack.enter_context(tracker())
        except CameraError:
            print("No camera: click pads or reconnect.")
        except Exception as error:
            print("Hand tracking unavailable:", error)
            if device is not None:
                device.release()
        return None, None

    def release_camera(device):
        try:
            if device is not None:
                device.release()
        finally:
            try:
                stack.close()
            except Exception as error:
                print("Hand tracker close:", error)

    camera, hands = (None, None) if args.no_camera else connect()
    launching = True
    try:
        begin = monotonic()
        window_active = True
        while window_active:
            frame = None
            if camera is not None:
                try:
                    ok, frame = camera.read()
                except (cv.error, OSError):
                    ok = False
                if not ok or frame is None or not frame.size:
                    release_camera(camera)
                    camera = hands = frame = None
                    setup.reset()
                    lock = None
            found, marks, conflict = {}, [], False
            if frame is not None and not screen.help:
                try:
                    found, marks, conflict = detect(frame, hands, players if responsive or counting else None)
                except Exception as error:
                    print("Cannot process hand data:", error)
                    release_camera(camera)
                    camera = hands = frame = None
                    setup.reset()
                    lock = None
            now = monotonic()
            for side, hand in players.items():
                hand.observe(now, hand_direction(found.get(side)))
            mode = (
                ("L KICK  /  R SNARE" if lock == "PAIR" else lock + " LOCK") if lock else source_name()
            )
            strikes = []
            sync_ms = SYNC_MS if sync_enabled else 0
            info = ""
            if counting and paused:
                info = "paused"
            elif setup.phase:
                info = setup.update(now)
            else:
                for side, hand in players.items():
                    prev, t0 = hand.tap.previous, hand.tap.last_t
                    if counting:
                        note = hand.counter.step(now, found.get(side), hand.tap.level, MIN_INTERVAL)
                        if note:
                            hand.hits += 1
                    else:
                        note = hand.play(now, found.get(side), lock, model, bank)
                    if note:
                        hits[note] += 1
                        flashes[note] = now + 0.18
                        strikes.append(
                            {
                                "ms": round((now - begin) * 1000),
                                "side": side,
                                "instrument": note,
                                "control": mode,
                                "sync_window_ms": sync_ms,
                                "sensitivity": hand.tap.level,
                                "velocity": 0.82 if counting else dynamics(prev, t0, hand.tap, now),
                            }
                        )
                        if counting:
                            strikes[-1]["fingers"] = hand.counter.pattern
                            strikes[-1]["selection_method"] = "finger_count"
                        else:
                            strikes[-1]["forward_fraction"] = round(hand.tap.meter, 3)
                            strikes[-1]["span_degrees"] = round(hand.tap.axis.span, 2)
                        if model and not lock:
                            # instrument는 시간 보정 후 실제로 재생한 악기다.
                            strikes[-1]["raw_label"] = hand.raw_label
                            strikes[-1]["raw_probability"] = (
                                round(hand.confidence, 6) if hand.raw_label else None
                            )
                            strikes[-1]["below_threshold"] = hand.below_threshold
                            if responsive:
                                strikes[-1]["snare_sign"] = "thumb_index" if model.snare_l else "V"
                                strikes[-1]["selection_method"] = (
                                    "thumb_index_rule" if note == "SNARE" and model.snare_l
                                    else "geom_mlp_and_shape"
                                )
                if strikes:
                    events.extend(strikes)
                    other = players["LEFT" if strikes[0]["side"] == "RIGHT" else "RIGHT"]
                    if counting:
                        gap = sync_ms if len(strikes) == 1 and other.counter.pending else 0
                    else:
                        gap = sync.window(sync_ms, other, responsive) if len(strikes) == 1 else 0
                    for strike in strikes:
                        strike["sync_window_ms"] = gap
                    pair = sync.submit(now, strikes, gap)
                    if pair:
                        for strike in pair:
                            flashes[strike["instrument"]] = now + 0.2
                        message, until = "SYNC    /", now + 0.32
                if counting:
                    info = "count"
                elif any(p.direction and not p.tap.axis for p in players.values()):
                    info = "calibrated half"
                elif any(p.tap.state == "RETURN" for p in players.values()):
                    info = "Return"
                elif any(p.tap.state == "CHOOSE SIGN" for p in players.values()) and not lock:
                    info = "Show a hand sign"
                if now < until:
                    info = message
            if conflict and not paused:
                info = "center line"
            ok_audio = kit.stream is not None or kit.folder is not None
            image = screen.panel(
                frame,
                marks,
                players,
                hits,
                flashes,
                now,
                info,
                setup.phase,
                setup.since,
                mode,
                VOLUME,
                ok_audio,
                sync_ms if counting else (min(100, sync_ms + 25) if sync_ms else 0),
                now - begin,
                conflict,
                camera is not None,
                SIGN_MAP,
                bool(bank),
            )
            cv.imshow(title, image)
            if launching:
                cv.setMouseCallback(title, screen.mouse)
                notify_launch("READY")
                launching = False
            k = cv.waitKey(1 if camera is not None else 16) & 255
            try:
                if cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                    break
            except cv.error:
                break
            if k != 255:
                screen.actions.append(chr(k).lower())
            while screen.actions:
                key = screen.actions.popleft()
                if key == "q" or (key == chr(27) and not screen.help):
                    window_active = False
                    break
                if key in ("h", chr(27)):
                    screen.help = not screen.help
                    for hand in players.values():
                        hand.clear_motion()
                    setup.drop_hold()
                    continue
                if key == "p":
                    try:
                        open_source(APP / "kit" / "credits.txt")
                    except OSError:
                        show_error("음원 출처 파일을 열 수 없어요.")
                    continue
                if screen.help:
                    continue
                if key == "retry" and camera is None:
                    camera, hands = connect()
                    if camera is None:
                        show_error(
                            "웹캠과 카메라 권한을 확인해 주세요. 다른 카메라 앱을 닫고 다시 연결할 수 있어요."
                        )
                elif key == "w":
                    screen.cam = not screen.cam
                elif key == "f" and responsive and not lock and not setup.phase:
                    sync.flush()
                    model.snare_l = not model.snare_l
                    screen.snare_l = model.snare_l
                    for hand in players.values():
                        hand.clear_motion()  # 손목 보정은 유지하고 바꾸기 전 타격은 해제
                    message, until = "snare_sign", monotonic() + 1.6
                elif key.startswith("vol/") or key == "mute":
                    if key == "mute":
                        if VOLUME > 0:
                            muted_volume = VOLUME
                            VOLUME = 0.0
                        else:
                            VOLUME = muted_volume
                    else:
                        VOLUME = int(key[4:]) / 100
                    kit.volume = VOLUME
                elif key.startswith("gain/"):
                    _, name, level = key.split("/")
                    if name in KEYS:
                        kit.gain_db[name] = max(-9, min(6, int(level)))
                elif key == "balance" or key == "a":
                    kit.balance = not kit.balance
                    message, until = "mix_toggle", monotonic() + 1.5
                elif key == "g":
                    kit.gain_db = dict.fromkeys(KEYS, 0)
                    message, until = "mix_reset", monotonic() + 1.5
                elif key in ("z", "x", "v"):
                    n = KEYS["zxv".index(key)]
                    kit.play(n)
                    flashes[n] = monotonic() + 0.18
                    hits[n] += 1
                    events.append(
                        dict(
                            ms=round((monotonic() - begin) * 1000),
                            side="PAD",
                            instrument=n,
                            control="PAD",
                            velocity=0.82,
                        )
                    )
                elif key in ("t", "b", "n", "j"):
                    names = {
                        "b": ["KICK", "SNARE"],
                        "n": ["KICK", "CYMBAL"],
                        "j": ["SNARE", "CYMBAL"],
                        "t": ["SNARE"],
                    }[key]
                    kit.play_many(names)
                    for n in names:
                        flashes[n] = monotonic() + 0.26
                    message, until = "LISTEN " + key, monotonic() + 1.5
                elif key == "c":
                    sync.flush()
                    hits, flashes, events, begin = counters()
                    for hand in players.values():
                        hand.hits = 0
                elif key == "s":
                    sync.flush()
                    sync_enabled = not sync_enabled
                elif counting and key in ("r", " ", "0", "m", "1", "2", "3", "u", "d"):
                    if key in ("r", " "):
                        sync.flush()
                        paused = not paused if key == " " else False
                        for hand in players.values():
                            hand.clear_motion()
                        until = 0.0
                elif key in ("r", " ") and camera is not None:
                    sync.flush()
                    setup.reset(start=key == " ")
                    lock = None
                    until = 0.0
                elif key in ("u", "d") and camera is not None:
                    sync.flush()
                    message, until = setup.manual(key), now + 1.7
                elif key in ("m", "0", "1", "2", "3"):
                    sync.flush()
                    lock = "PAIR" if key == "m" else (None if key == "0" else KEYS[int(key) - 1])
                    for hand in players.values():
                        hand.clear_motion()
                    until = 0.0
                elif key in ("+", "=", "-", "_") or key.startswith("level/"):
                    for hand in players.values():
                        hand.tap.level = (
                            int(key[-1])
                            if key.startswith("level/")
                            else max(1, min(5, hand.tap.level + (1 if key in ("+", "=") else -1)))
                        )
                        hand.clear_motion()
                elif key == "e":
                    try:
                        open_source()
                        message, until = "editor, settings", now + 3
                    except OSError:
                        show_error("설정 파일을 열 수 없어요.")
                elif key == "l":
                    try:
                        reload_settings()
                    except (OSError, UnicodeError, SyntaxError, ValueError, TypeError) as exc:
                        message, until = "Check settings.", now + 4
                        show_error("설정을 확인해 주세요. 이전 설정을 유지합니다.\n" + str(exc))
                    else:
                        kit.volume = VOLUME
                        bank = {} if model or args.mode == "count" else read_profile()
                        for hand in players.values():
                            hand.tap.level = SENSITIVITY
                            hand.clear_motion()
                        message, until = "Applied", now + 2
    finally:
        sync.flush()
        release_camera(camera)
        cv.destroyAllWindows()
        kit.close()
        save_mix(kit, mix_file)
        if any(p.tap.axis for p in players.values()) or events:
            out = root / "results"
            path = out / ("studio_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
            record = {
                "source": source_name(),
                "unit": "trigger requests, not classification accuracy",
                "side_basis": "mirrored screen half",
                ("count_requests" if counting else "forward_requests"): hits,
                "paired_hits": sum("pair_at_ms" in event for event in events) // 2,
                "by_side": {
                    **{s: p.hits for s, p in players.items()},
                    "PAD": sum(e["side"] == "PAD" for e in events),
                },
                "events": events,
                "sensitivity": players["LEFT"].tap.level,
                "span_degrees_by_side": {
                    s: round(p.tap.axis.span, 2) if p.tap.axis else None for s, p in players.items()
                },
            }
            try:
                out.mkdir(exist_ok=True)
                path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            except OSError as err:
                print("연주 기록을 저장하지 못했습니다.", err)


def check_runtime():
    if __package__:
        from .sound import Drums
        from .ui import Studio
    else:
        from sound import Drums
        from ui import Studio
    frame = np.zeros((480, 640, 3), np.uint8)
    with tracker() as hands:
        found, marks, conflict = detect(frame, hands)
        assert not found and not marks and not conflict
    screen = Studio()
    for help_on in [False, True]:
        screen.help = help_on
        rendered = screen.panel(
            frame,
            [],
            {s: HandPlayer(s) for s in SIDES},
            dict.fromkeys(KEYS, 0),
            dict.fromkeys(KEYS, 0.0),
            monotonic(),
            "",
            0,
            None,
            "HAND SIGNS",
            0.8,
            True,
            SYNC_MS,
            0.0,
            False,
            True,
            SIGN_MAP,
        )
        assert rendered.max() > 175 and rendered.shape[-1] == 3
    for hz in (44100, 48000):
        kit = Drums(0.8, hz)
        assert all(len(kit.sounds[k]) == 6 for k in KEYS)
        kit.play_many(KEYS)
        mixed = np.zeros((4096, 2), np.float32)
        kit._callback(mixed, len(mixed), None, None)
        assert np.isfinite(mixed).all() and 0.01 < np.abs(mixed).max() <= 1.0
    if os.name == "nt":
        import sounddevice as sd

        print("PortAudio", sd.get_portaudio_version())
    print("[OK] Hand tracking, UI, stereo drum voices", flush=True)
    self_test()


class CameraError(RuntimeError):
    pass


def notify_launch(value):
    print("AIRDRUM_" + value, flush=True)


def notice(body, title="AirDrum Studio", style=0x40):
    if sys.platform == "win32":
        import ctypes

        return ctypes.windll.user32.MessageBoxW(None, body, title, style | 0x10000)
    print(title, body)
    return 2


def show_error(message):
    return notice(message, "AirDrum Studio  |  실행 안내", 0x10)


def open_camera(cv, index):
    # Check a real frame before committing to a backend. Keep the user's camera first.
    for n in dict.fromkeys((index, 0, 1, 2)):
        for backend in (cv.CAP_DSHOW, cv.CAP_MSMF) if os.name == "nt" else (cv.CAP_ANY,):
            cap = None
            good = False
            try:
                cap = cv.VideoCapture(n, backend)
                if cap.isOpened():
                    # Standard VGA keeps the tracking latency close to the source program.
                    cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
                    try:
                        cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
                    except (cv.error, OSError):
                        pass
                    for _ in range(3):
                        ok, sample = cap.read()
                        if ok and sample is not None and sample.size > 0:
                            print("Camera", n, "backend", backend, flush=True)
                            good = True
                            return cap
            except (cv.error, OSError) as error:
                print("Camera", n, backend, error)
            finally:
                if cap is not None and not good:
                    cap.release()
    raise CameraError("웹캠에서 영상을 받을 수 없어요.")


def main():
    os.environ.update(
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        GLOG_minloglevel="2",
        OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS="0",
    )
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="AirDrum Studio 2.1")
    parser.add_argument("--check", action="store_true", help="MediaPipe, UI, 음원, 타격 판정 점검")
    parser.add_argument("--test", action="store_true", help="가상 손목 움직임으로 타격 점검")
    parser.add_argument("--camera", type=int, default=None, help="카메라 장치 번호")
    parser.add_argument(
        "--no-camera", action="store_true", help="처음에 카메라를 열지 않고 패드로 연주"
    )
    parser.add_argument(
        "--mode",
        choices=("count", "live", "fast", "mlp", "mean", "geom"),
        default=MODE,
        help="count는 손가락 1·2·3개, live는 손목 양손 연주, fast는 손목 규칙, 나머지는 30프레임 학습 모델",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.35, help="실시간 악기 선택의 최소 확률 (0~1)"
    )
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must lie in [0,1]")
    if args.mode == "count" and (args.test or args.check):
        if __package__:
            from .check_count import main as count_test
        else:
            from check_count import main as count_test
        count_test()
        if args.test and not args.check:
            return
    if args.test and not args.check:
        self_test()
        return

    if args.check:
        model = load_predictor(args.mode, getattr(args, "threshold", 0.35))
        if model is not None:
            model.check()
        check_runtime()
        return
    ROOT.mkdir(exist_ok=True, parents=True)
    if not FILE.exists():
        FILE.write_text((APP / "defaults.txt").read_text(encoding="utf-8-sig"), encoding="utf-8-sig")
    try:
        reload_settings()
    except (SyntaxError, ValueError, OSError, UnicodeError, TypeError) as err:
        notify_launch("DIALOG")
        show_error(
            "저장한 설정을 읽지 못해 기본 설정으로 시작해요.\nE를 눌러 설정을 확인해 주세요.\n\n"
            + str(err)
        )
    if args.camera is None:
        args.camera = CAMERA
    while True:
        try:
            notify_launch("CAMERA")
            run_camera(ROOT, args)
            return
        except CameraError as err:
            notify_launch("DIALOG")
            if (
                notice(
                    str(err) + "\n\n웹캠 연결과 Windows의 카메라 권한을 확인해 주세요.\n"
                    "카메라를 사용하는 다른 앱을 종료한 뒤 다시 시도하세요.",
                    "AirDrum Studio  |  카메라 확인",
                    0x35,
                )
                != 4
            ):
                return


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        traceback.print_exc()
        notify_launch("DIALOG")
        if "--check" not in sys.argv and "--test" not in sys.argv:
            msg = "에어드럼을 시작하지 못했어요.\n\n"
            if isinstance(err, ImportError) and "cv2" in str(err):
                msg += "Windows N 버전이면 미디어 기능 팩 설치 여부를 확인해 주세요.\n"
            show_error(msg + str(err)[:320] + "\n\n자세한 오류는 터미널에서 확인해 주세요.")
        sys.exit(12)

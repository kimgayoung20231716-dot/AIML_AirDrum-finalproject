"""AirDrum Studio. Real-time performance display and mouse controls."""

import sys
from collections import deque
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "art"
W, H = 1248, 752
BG = "#101114"
SURFACE = "#1B1D21"
STROKE = "#33353A"
MILK = "#F6F6F5"
SOFT = "#A5A7B0"
AMBER = "#FF7143"
MINT = "#48E0C1"
HONEY = "#FFCB60"
KEYS = ("KICK", "SNARE", "CYMBAL")
LABELS = ("Kick", "Snare", "Cymbal")
INK = (AMBER, MINT, HONEY)
SIDES = ("LEFT", "RIGHT")
STATE = {
    "READY": "준비 완료",
    "CONFIRM": "확인 중",
    "SHOW HAND": "손을 보여 주세요",
    "CHOOSE SIGN": "손 모양 선택",
    "BACK": "손목 세우기",
    "RETURN": "손목 세우기",
    "HIT": "HIT",
    "TILT FORWARD": "앞으로 기울이기",
    "STRAIGHT": "손목 세우기",
}


def rgb(s):
    return tuple(bytes.fromhex(s[1:]))


def mix(a, b, t):
    return tuple(int(v * (1.0 - t) + w * t) for v, w in zip(rgb(a), rgb(b)))


@lru_cache(80)
def font(size, style):
    name = {"b": "bold.ttf", "r": "reg.ttf", "m": "mono.ttf", "k": "kr.otf", "kb": "kb.otf"}[style]
    return ImageFont.truetype(str(ASSETS / name), size, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(900)
def label(s, size, style):
    if style in ("r", "b") and any(ord(c) >= 0xAC00 for c in s):
        style = "k" if style == "r" else "kb"
    f = font(size * 2, style)
    l, t, r, b = f.getbbox(s)
    w, h = max(1, round((r - l) * 0.5)), max(1, round((b - t) * 0.5))
    m = Image.new("L", (w * 2 + 4, h * 2 + 4), 0)
    ImageDraw.Draw(m).text((2 - l, 2 - t), s, fill=255, font=f)
    return m.resize((w + 2, h + 2), Image.Resampling.LANCZOS)


def txt(im, x, y, s, sz, col=MILK, st="r", anchor="l"):
    m = label(str(s), sz, st)
    x = int(x) - (m.width // 2 if anchor == "c" else m.width - 1 if anchor == "r" else 1)
    y = round(y - m.height * 0.5)
    im.paste(col, (x, y, x + m.width, y + m.height), m)


def count_readout(im, draw, x, index, hand, now, visible, paused):
    counter = hand.counter
    ink = INK[index]
    state = counter.state
    shape = {"0000":"주먹", "1000":"검지", "1100":"검지 + 중지",
             "1110":"검지 + 중지 + 약지", "1111":"펼친 손"}.get(counter.pattern, "확인 중")
    status = {"WAIT":"다시 주먹", "HIT":"다시 주먹", "FIST":"주먹 확인 중",
              "OPEN":"다시 주먹", "READY":"준비 완료", "PENDING":"확인 중",
              "UNCLEAR":"손 모양 확인"}.get(state, "주먹으로 시작")
    if counter.last_note is None and state == "WAIT":
        status = "주먹으로 시작"
    if not visible or paused:
        shape, status = "—", "일시정지" if paused else "손을 보여 주세요"
    elif counter.last_note and 0 <= now - counter.last_hit < 0.135 and not counter.armed:
        status = LABELS[KEYS.index(counter.last_note)] + "  HIT"
    box(draw, (x, 502, x+22, 526), 6, mix("#181A20", ink, 0.14))
    txt(im, x+11, 514, "LR"[index], 14, ink, "b", "c")
    txt(im, x+34, 514, shape, 15, MILK, "b")
    txt(im, x+332, 514, status, 14, ink if visible and not paused else SOFT, "b", "r")
    pattern = counter.pattern if visible and not paused and counter.pattern else "----"
    for j, name in enumerate(("검지", "중지", "약지", "새끼")):
        xx = x + j*85
        flag = pattern[j]
        color = ink if flag == "1" else HONEY if flag == "?" else SOFT
        box(draw, (xx, 533, xx+77, 554), 5,
            mix("#22242A", ink, 0.22) if flag == "1" else "#22242A")
        dot(draw, xx+14, 543, 3, color if flag in "1?" else "#474A52")
        txt(im, xx+44, 543, name, 12, color, "b", "c")


def model_readout(im, draw, x, index, hand, state, visible, snare_l=False):
    """위에는 임계값 적용 전 모델 출력, 아래에는 타격 규칙으로 유지한 악기를 그린다."""
    color = INK[index]
    box(draw, (x, 506, x + 22, 530), 6, mix("#181A20", color, 0.14))
    txt(im, x + 11, 518, "LR"[index], 14, color, "b", "c")
    if hand.responsive:
        # 최상위 예측만으로는 소리가 나지 않는다. 실제 확인된 모양과 악기를 강조한다.
        name = hand.tap.selected if visible else None
        shape = {"KICK": "주먹", "SNARE": "엄지 + 검지" if snare_l else "브이", "CYMBAL": "펼친 손"}.get(name, "—")
        chosen = LABELS[KEYS.index(name)] if name else "—"
        ink = INK[KEYS.index(name)] if name else SOFT
        txt(im, x + 34, 506, "손 모양", 13, SOFT, "b")
        txt(im, x + 107, 506, shape, 15, MILK if name else SOFT, "b")
        if hand.raw_label and not name:
            txt(im, x + 332, 506, "1 / 2" if hand.frames else "보류", 13, HONEY, "b", "r")
        txt(im, x + 34, 530, "선택 악기", 13, SOFT, "b")
        txt(im, x + 107, 530, chosen, 18, ink, "b")
        txt(im, x + 332, 530, state, 14, color if visible else SOFT, "b", "r")
        return
    txt(im, x + 34, 506, "모델 예측", 13, SOFT, "b")
    txt(im, x + 34, 530, "선택 악기", 13, SOFT, "b")
    if hand.raw_label is not None:
        raw = LABELS[KEYS.index(hand.raw_label)]
        txt(im, x + 107, 506, raw, 16, MILK, "b")
        if hand.below_threshold:
            txt(im, x + 247, 506, "보류", 13, HONEY, "b", "r")
        txt(
            im,
            x + 332,
            506,
            f"{hand.confidence:.1%}",
            16,
            HONEY if hand.below_threshold else MILK,
            "m",
            "r",
        )
    else:
        txt(im, x + 107, 506, "—", 16, SOFT, "b")
        if 0 < len(hand.frames) < hand.frames.maxlen:
            txt(im, x + 332, 506, f"{len(hand.frames)} / {hand.frames.maxlen}", 14, SOFT, "m", "r")
    selected = hand.tap.selected if visible else None
    name = LABELS[KEYS.index(selected)] if selected else "—"
    txt(im, x + 107, 530, name, 16, color if selected else SOFT, "b")
    txt(im, x + 332, 530, state, 14, color if visible else SOFT, "b", "r")


def box(d, rect, r, fill, edge=None, width=1):
    d.rounded_rectangle(rect, r, fill=fill, outline=edge, width=width)


def key(im, x, y, s, active=False):
    w = 20 if len(s) == 1 else 52
    d = ImageDraw.Draw(im)
    box(
        d,
        (x, y - 11, x + w, y + 10),
        5,
        "#D6542B" if active else "#292B30",
        None if active else "#404249",
    )
    txt(im, x + w // 2, y, s, 12, MILK if active else "#D2D3D8", "m", "c")


def dot(d, x, y, r, c):
    d.ellipse((x - r, y - r, x + r, y + r), fill=c)


def graphic(im, x, y, kind, color, unit=21):
    m = icon(kind, unit)
    im.paste(color, (x - unit // 2, y - unit // 2, x - unit // 2 + unit, y - unit // 2 + unit), m)


@lru_cache(42)
def icon(kind, size):
    if kind == "hand-reverse":
        return icon("hand", size).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    a = Image.new("L", (96, 96))
    d = ImageDraw.Draw(a)

    def line(pts, w=1.7):
        d.line(
            [(round(x * 4), round(y * 4)) for x, y in pts], fill=255, width=round(w * 4), joint="curve"
        )

    def rr(x, y, r, b, rad, fill=None):
        d.rounded_rectangle((x * 4, y * 4, r * 4, b * 4), 4 * rad, fill=fill, outline=255, width=7)

    if kind == "logo":
        for x, h in ((3, 3.5), (7.5, 7), (12, 10), (16.5, 6.6), (21, 3)):
            t = h * 0.23
            line([(x - t, 12 + h), (x + t, 12 - h)], 3.3)
            for sx, sy in [(x - t, 12 + h), (x + t, 12 - h)]:
                dot(d, sx * 4, sy * 4, 6.6, 255)
    elif kind == "speaker" or kind == "muted":
        line([(3, 9), (7, 9), (12, 4), (12, 20), (7, 15), (3, 15), (3, 9)])
        if kind == "speaker":
            for r in (6, 10):
                d.arc(
                    (4 * (11 - r), 4 * (12 - r), 4 * (11 + r), 4 * (12 + r)), -46, 46, fill=255, width=7
                )
        else:
            line([(16, 9), (22, 15)])
            line([(16, 15), (22, 9)])
    elif kind == "eye":
        line(
            [
                (1, 12),
                (4, 8.5),
                (8, 6),
                (12, 5),
                (16, 6),
                (20, 8.5),
                (23, 12),
                (20, 15.5),
                (16, 18),
                (12, 19),
                (8, 18),
                (4, 15.5),
                (1, 12),
            ]
        )
        d.ellipse((35, 35, 61, 61), outline=255, width=7)
    elif kind == "cam":
        rr(2, 6, 16, 18, 2.5)
        line([(16, 10), (22, 6), (22, 18), (16, 14)])
    elif kind == "key":
        rr(1, 5, 23, 19, 3)
        for cy in (9, 12):
            for cx in (5, 8.5, 12, 15.5, 19):
                dot(d, cx * 4, cy * 4, 3.2, 255)
        line([(7, 15.5), (17, 15.5)])
    elif kind == "reset":
        d.arc((12, 12, 84, 84), -140, 155, fill=255, width=8)
        line([(3, 3), (3, 10), (10, 10)])
    elif kind == "sync":
        line([(2, 9), (5, 6), (19, 6), (16, 3)])
        line([(19, 6), (16, 9)])
        line([(22, 15), (19, 18), (5, 18), (8, 21)])
        line([(5, 18), (8, 15)])
    elif kind == "play":
        d.polygon([(28, 12), (84, 48), (28, 84)], fill=255)
    elif kind == "target":
        d.ellipse((17, 17, 79, 79), outline=255, width=7)
        for ax, ay in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
            line([(12 + ax * 6, 12 + ay * 6), (12 + ax * 11, 12 + ay * 11)], 2)
        dot(d, 48, 48, 8, 255)
    elif kind == "hand":
        line(
            [
                (6, 13),
                (6, 6),
                (7, 4.5),
                (9.2, 5),
                (9.3, 11),
                (9.3, 3),
                (11, 2),
                (12.6, 3),
                (12.6, 11),
                (12.6, 4),
                (14.3, 3),
                (15.8, 4),
                (15.8, 11),
                (15.8, 7),
                (17.5, 6),
                (19, 7),
                (19, 15),
                (17.5, 19),
                (15, 21),
                (10, 21),
                (7.5, 19),
                (2.2, 12.5),
                (2.5, 11),
                (4, 10.5),
                (7, 13.8),
            ],
            1.5,
        )
    elif kind == "signal":
        for n, h in enumerate([4, 8, 14, 19]):
            rr(2 + n * 5.5, 21 - h, 5 + n * 5.5, 21, 1, 255)
    return a.resize((size, size), Image.Resampling.LANCZOS)


def field():
    y, x = np.ogrid[:392, :756]
    back = np.full((392, 756, 3), [20.0, 22.0, 26.0], dtype=np.float32)
    for i, col in enumerate(((26, 8, 2), (0, 18, 16))):
        f = np.exp(-(((x - (185 + 386 * i)) / 171) ** 2) - ((y - 210) / 148) ** 2)
        back += f[:, :, None] * np.array(col)
    back[14::18, 9::18] += 23
    back[15::18, 9::18] += 14
    back[14::18, 10::18] += 14
    back[15::18, 10::18] += 12
    return Image.fromarray(back.astype(np.uint8))


@lru_cache(24)
def pad(i, state):
    w, h = 414, 132
    color = INK[i]
    y, x = np.ogrid[:h, :w]
    panel = np.full((h, w, 3), [27.0, 29.0, 33.0], dtype=np.float32)
    panel += (
        np.exp(-(((x - 76) / 112) ** 2) - ((y - 59) / 89) ** 2)[:, :, None]
        * np.array(rgb(color))
        * (0.14 + state * 0.045)
    )
    panel += np.linspace(2, -1, h)[:, None, None]
    if state >= 2:
        panel += np.array(rgb(color)) * 0.049 * (state - 1)
    a = Image.fromarray(panel.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(a)
    # Instrument asset and type are static, cached at native display resolution.
    inst = Image.open(ASSETS / (KEYS[i].lower() + ".png")).convert("RGBA")
    inst.thumbnail((162, 122), Image.Resampling.LANCZOS)
    pos = (82 - inst.width // 2, 66 - inst.height // 2 - (2 if state >= 3 else 0))
    a.paste(inst, pos, inst)
    txt(a, 171, 34, LABELS[i], 25, MILK, "b")
    box(d, (171, 58, 176, 71), 2, color)
    mask = Image.new("L", (w, h))
    box(ImageDraw.Draw(mask), (0, 0, w - 1, h - 1), 15, 255)
    out = Image.new("RGB", (w, h), BG)
    out.paste(a, (0, 0), mask)
    edge = (
        STROKE
        if state == 0
        else "#575961"
        if state == 1
        else mix("#35373d", color, 0.6)
        if state == 2
        else color
    )
    box(ImageDraw.Draw(out), (0, 0, w - 1, h - 1), 15, None, edge, 2 if state >= 3 else 1)
    return out


def header():
    a = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(a)
    graphic(a, 49, 39, "logo", AMBER, 41)
    txt(a, 83, 39, "AirDrum", 30, MILK, "b")
    txt(a, 218, 42, "STUDIO", 16, AMBER, "m")
    d.line((28, 77, 1220, 77), STROKE)
    d.line((817, 27, 817, 51), STROKE)
    d.line((1072, 27, 1072, 51), STROKE)

    txt(a, 809, 115, "Acoustic Kit", 23, MILK, "b")
    box(d, (28, 98, 783, 565), 17, SURFACE, STROKE)
    d.line((405, 505, 405, 549), STROKE)
    box(d, (28, 586, 1219, 673), 15, SURFACE, STROKE)
    return a


LINKS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]
TIPS = {4, 8, 12, 16, 20}


def draw_hands(img, marks, camera, rect, conflict, visible=None):
    if not marks:
        return img
    x0, y0, w, h = rect
    base = np.array(img)
    accent = np.zeros_like(base)
    groups = []
    for mark in marks:
        pts = [(round(x0 + (1 - p.x) * w), round(y0 + p.y * h)) for p in mark.landmark]
        if len(pts) != 21:
            continue
        left = sum(pts[i][0] for i in (0, 5, 9, 13, 17)) / 5 < 378
        if len(marks) == 1 and visible and sum(visible) == 1:
            left = visible[0]
        col = rgb(HONEY if conflict else (AMBER if left else MINT))
        groups.append((pts, col))
        for a, b in LINKS:
            cv.line(accent, pts[a], pts[b], col, 7, cv.LINE_AA)
        for i in TIPS:
            cv.circle(accent, pts[i], 10, col, -1, cv.LINE_AA)
    if not camera:
        low = cv.resize(accent, (189, 98), interpolation=cv.INTER_AREA)
        cv.GaussianBlur(low, (11, 11), 2.8, dst=low)
        cv.addWeighted(base, 1, cv.resize(low, (756, 392)), 0.52, 0, dst=base)
    for pts, col in groups:
        for a, b in LINKS:
            if camera:
                cv.line(base, pts[a], pts[b], (18, 19, 22), 5, cv.LINE_AA)
            cv.line(base, pts[a], pts[b], col, 2, cv.LINE_AA)
        for i, p in enumerate(pts):
            if i in TIPS or i == 0:
                cv.circle(base, p, 8 if i else 9, col, 1, cv.LINE_AA)
                cv.circle(base, p, 4 if i else 5, col, -1, cv.LINE_AA)
                cv.circle(base, p, 2, (248, 250, 249), -1, cv.LINE_AA)
            else:
                cv.circle(base, p, 4, col, -1, cv.LINE_AA)
                cv.circle(base, p, 2, (25, 31, 38), -1, cv.LINE_AA)
    return Image.fromarray(base)


def show_message(info, phase, ready, tracking, mode, manual, connected):
    if not connected:
        return ("패드 연주", "오른쪽 악기를 클릭하거나 Z, X, V 키로 연주하세요.")
    if "center line" in info:
        return ("양손을 벌려 주세요", "중앙선을 기준으로 양쪽에 한 손씩 보여 주세요.")
    if phase:
        text = "손목을 세워 주세요" if phase == 1 else "손목을 카메라 쪽으로 기울여 주세요"
        sub = (
            "움직이지 말고 잠시 유지하세요."
            if tracking == 2
            else "중앙선을 기준으로 양쪽에 한 손씩 보여 주세요."
        )
        if phase == 2 and "your LEFT" in info:
            sub = "화면 왼쪽 손을 조금 더 기울이세요."
        if phase == 2 and "your RIGHT" in info:
            sub = "화면 오른쪽 손을 조금 더 기울이세요."
        return (text, sub)
    if any(
        s in info
        for s in ("settings.", "settings ", "editor,", "Applied", "Check settings", "reading settings")
    ):
        if "Check settings" in info:
            return ("설정 확인 필요", "입력값을 확인한 뒤 L 키로 다시 불러오세요.")
        if "Applied" in info:
            return ("설정 적용 완료", "새 음량과 타격 감도를 적용했어요.")
        return ("설정 편집", "설정을 저장한 뒤 연주 창에서 L 키를 누르세요.")
    if "Show just one" in info:
        return ("한 손 보정", "한쪽에 한 손만 보여 주세요.")
    if "Hold still on one" in info:
        return ("한 손 보정", "손목을 세운 채 잠시 멈춘 뒤 다시 시도하세요.")
    if "distinct forward" in info:
        return ("한 손 보정", "손목을 조금 더 앞으로 기울인 뒤 D 키를 누르세요.")
    if "U with your wrist" in info:
        return ("한 손 보정", "먼저 손목을 세운 채 U 키를 누르세요.")
    if manual:
        return ("한 손 보정", "손목을 카메라 쪽으로 기울인 채 D 키를 누르세요.")
    if not ready:
        return ("양손을 준비해 주세요", "화면 양쪽에 한 손씩 놓고 양손 보정을 시작하세요.")
    if not tracking:
        return ("손을 화면 안으로 옮겨 주세요", "보정한 위치에 손을 다시 보여 주세요.")
    if "calibrated half" in info:
        return ("보정한 쪽으로 손을 옮겨 주세요", "양손을 사용하려면 다시 보정하세요.")
    if "SYNC    /" in info:
        return ("동시 타격", "두 손의 소리를 함께 재생했어요.")
    if "Return" in info:
        return ("손목을 다시 세워 주세요", "준비가 되면 앞으로 꺾어 다음 소리를 내세요.")
    if "Show a hand sign" in info:
        return ("손 모양으로 악기 선택", "주먹은 킥, 브이는 스네어, 펼친 손은 심벌이에요.")
    return ("연주 중", "손목을 카메라 쪽으로 꺾어 치고 다시 세우세요.")


@lru_cache(3)
def peaks(i):
    import wave

    with wave.open(str(ASSETS.parent / "kit" / (KEYS[i].lower() + "_3.wav")), "rb") as f:
        length = f.getnframes() / f.getframerate()
        signal = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, 2)
        mono = np.abs(signal.astype(np.float32)).max(1)
    peaks = np.array([float(y.max()) for y in np.array_split(mono, 146)])
    peaks = np.power(peaks / max(1.0, peaks.max()), 0.61)
    return length, peaks


def draw_waves(plate, flashes, now, hits):
    d = ImageDraw.Draw(plate)
    for i, keyname in enumerate(KEYS):
        y = 114 + i * 102
        color = INK[i]
        length, bars = peaks(i)
        timepos = now - flashes[keyname] + 0.18
        hot = flashes[keyname] > 0 and 0 <= timepos < length
        tpos = int(146 * timepos / length)
        txt(plate, 26, y - 9, LABELS[i], 18, color if hot else MILK, "b")
        txt(plate, 26, y + 17, f"{length:.2f} s", 13, SOFT, "m")
        for j, v in enumerate(bars):
            x = 144 + 4 * j
            h = max(1, round(37 * v))
            fg = mix("#24262A", color, (0.35 if j > tpos else 1.0) if hot else 0.58)
            d.line((x, y - h, x, y + h), fg, 2)
        if hot:
            x = 144 + 4 * tpos
            d.line((x, y - 40, x, y + 40), MILK)
            d.polygon(((x - 3, y - 41), (x + 3, y - 41), (x, y - 36)), fill=MILK)
        if i < 2:
            d.line((26, y + 51, 728, y + 51), "#303136")


class Studio:
    def __init__(self):
        self.base = header()
        self.bg = field()
        self.mix = None
        self.cam = False
        self.actions = deque(maxlen=20)
        self.hover = ""
        self.drag = False
        self.scale = 1.0
        self.targets = []
        self.help = False
        self.snare_l = True
        self.counting = False
        self.mask = Image.new("L", (756, 392))
        box(ImageDraw.Draw(self.mask), (0, 0, 755, 415), 17, 255)
        if sys.platform == "win32":
            import ctypes

            u = ctypes.windll.user32
            self.scale = max(
                0.45, min(1.0, (u.GetSystemMetrics(0) - 32) / W, (u.GetSystemMetrics(1) - 106) / H)
            )

    def area(self, x, y, x2, y2, name):
        self.targets.append((x, y, x2, y2, name))

    def mouse(self, event, x, y, flags, userdata=None):
        x, y = round(x / self.scale), round(y / self.scale)
        self.hover = next(
            (n for a, b, c, d, n in reversed(self.targets) if a <= x <= c and b <= y <= d), ""
        )
        if event == cv.EVENT_LBUTTONUP:
            self.drag = False
        if event == cv.EVENT_LBUTTONDOWN:
            self.drag = (
                self.hover if self.hover == "volume" or self.hover.startswith("gain/") else False
            )
            if self.hover and not self.drag:
                self.actions.append(self.hover)
        if self.drag and (
            event == cv.EVENT_LBUTTONDOWN
            or event == cv.EVENT_MOUSEMOVE
            and flags & cv.EVENT_FLAG_LBUTTON
        ):
            if self.drag == "volume":
                if self.actions and self.actions[-1].startswith("vol/"):
                    self.actions.pop()
                self.actions.append("vol/" + str(max(0, min(100, round((x - 890) / 1.05)))))
            else:
                if self.actions and self.actions[-1].startswith(self.drag):
                    self.actions.pop()
                self.actions.append(self.drag + "/" + str(max(-9, min(6, round((x - 977) / 10) - 9))))
        if event == cv.EVENT_MOUSEMOVE and not flags & cv.EVENT_FLAG_LBUTTON:
            self.drag = False

    def button(self, im, x, y, w, h, action, caption, glyph=None, hot=None, primary=False, sel=False):
        self.area(x, y, x + w, y + h, action)
        d = ImageDraw.Draw(im)
        over = self.hover == action
        if primary:
            bg, edge, fg = ("#FF905F" if over else AMBER), None, "#150F0E"
        elif sel:
            bg, edge, fg = "#3A3D44", "#50535C", MILK
        else:
            bg, edge, fg = (
                ("#31343A" if over else "#222429"),
                "#3C3E45",
                ("#F3F3F3" if over else "#D9DADF"),
            )
        box(d, (x, y, x + w, y + h), 10, bg, edge)
        sz = 13 if action in ("b", "n", "j") else 15
        ww = label(caption, sz, "b").width
        xp = x + (w - ww - (28 if glyph else 0) - ((63 if len(hot) > 1 else 30) if hot else 0)) // 2
        if glyph:
            graphic(im, xp + 9, y + h // 2, glyph, fg, 19)
            xp += 28
        txt(im, xp, y + h // 2, caption, sz, fg, "b")
        if hot:
            key(im, xp + ww + 10, y + h // 2, hot, primary)

    def panel(
        self,
        frame,
        marks,
        players,
        hits,
        flashes,
        now,
        info,
        phase,
        hold,
        mode,
        volume,
        audio,
        sync,
        elapsed,
        conflict,
        connected,
        signs,
        custom=False,
    ):
        self.targets = []
        a = self.base.copy()
        d = ImageDraw.Draw(a)
        balanced = self.mix.balance if self.mix else True
        self.area(342, 17, 538, 61, "balance")
        box(d, (342, 19, 538, 59), 10, "#26292B" if self.hover == "balance" else "#1C1F22", STROKE)
        txt(a, 357, 39, "자동 밸런스", 15, MILK, "b")
        key(a, 446, 39, "A")
        box(d, (485, 28, 524, 50), 11, MINT if balanced else "#4C4D55")
        dot(d, 513 if balanced else 496, 39, 8, "#132720" if balanced else "#D1D2D4")
        self.button(a, 976, 99, 130, 32, "g", "음량 초기화", None, "G")
        if connected:
            txt(a, 637, 39, "감도", 15, "#CDCED4", "b")
            for i in range(5):
                x = 685 + i * 22
                c = AMBER if i < players["LEFT"].tap.level else "#3D4046"
                box(d, (x, 33, x + 16, 45), 3, c if self.hover != "level/" + str(i + 1) else "#FFAA7C")
                self.area(x - 3, 22, x + 19, 57, "level/" + str(i + 1))
        else:
            txt(a, 734, 39, "웹캠 미연결", 15, SOFT, "b", "c")
        graphic(
            a, 860, 39, "speaker" if volume > 0 and audio else "muted", MILK if audio else AMBER, 23
        )
        self.area(835, 20, 877, 57, "mute")
        box(d, (890, 37, 995, 41), 2, "#414248")
        p = 890 + round(volume * 105)
        if p > 891:
            box(d, (890, 37, p, 41), 2, AMBER)
        dot(d, p, 39, 8 if self.hover == "volume" else 6, MILK)
        txt(
            a,
            1050,
            39,
            f"{round(volume * 100)}%" if audio else "꺼짐",
            15,
            MILK if audio else AMBER,
            "m" if audio else "b",
            "r",
        )
        self.area(882, 21, 1002, 59, "volume")
        self.button(a, 1096, 19, 123, 40, "h", "도움말", "key", "H")
        counting = mode == "COUNT"
        paused = counting and info == "paused"
        visible = [players[s].direction is not None for s in SIDES]
        seen = sum(visible)
        ready = (any(p.counter.armed for p in players.values()) and not paused
                 if counting else any(p.tap.axis for p in players.values()))
        live = self.cam and connected and frame is not None
        if live:
            h, w = frame.shape[:2]
            ratio = min(756 / w, 392 / h)
            sw, sh = round(w * ratio), round(h * ratio)
            pos = ((756 - sw) // 2, (392 - sh) // 2, sw, sh)
            plate = self.bg.copy()
            shot = cv.resize(cv.flip(frame, 1), (sw, sh), interpolation=cv.INTER_LINEAR)
            plate.paste(Image.fromarray(cv.cvtColor(shot, cv.COLOR_BGR2RGB)), pos[:2])
        else:
            plate = self.bg.copy()
            pos = (0, 0, 756, 392)
        plate = draw_hands(plate, marks, live, pos, conflict, visible)
        sd = ImageDraw.Draw(plate)
        for y in range(16, 390, 11) if connected else []:
            sd.line((378, y, 378, y + 4), fill="#6C6E75" if live else "#4A4C53")
        # Alignment guides disappear as each hand is tracked.
        if not connected:
            draw_waves(plate, flashes, now, hits)
        for i, x in enumerate((189, 567) if connected else ()):
            cc = INK[i]
            if not visible[i] and not live:
                if connected:
                    col = mix("#22242A", cc, 0.37)
                    for ax in (-1, 1):
                        for ay in (-1, 1):
                            xx, yy = x + ax * 68, 201 + ay * 78
                            sd.line((xx - ax * 18, yy, xx, yy, xx, yy - ay * 18), fill=col, width=2)
                    graphic(
                        plate, x, 191, "hand-reverse" if not i else "hand", mix("#35383D", cc, 0.58), 58
                    )
                    txt(
                        plate,
                        x,
                        243,
                        "왼손" if i == 0 else "오른손",
                        15,
                        mix("#797C84", cc, 0.6),
                        "b",
                        "c",
                    )
                else:
                    graphic(plate, x, 195, "logo", cc, 60)
                    txt(
                        plate, x, 250, "웹캠 미연결" if i == 0 else "패드 사용 가능", 16, MILK, "b", "c"
                    )
            if not live:
                for j in range(3):
                    x1 = 18 + i * 694 + j * 10
                    sd.line((x1, 369, x1 + 4, 362), mix("#2F3139", cc, 0.42), width=2)
        # Tracking readout shares a compact dark backing in webcam mode.
        box(sd, (16, 14, 175, 48), 9, "#141518" if live else "#1C1E23", "#31343B")
        dot(sd, 34, 31, 4, MINT if connected else HONEY)
        txt(plate, 48, 31, "LIVE" if connected else "PADS", 13, MILK, "b")
        sd.line((93, 24, 93, 38), "#4A4B53")
        txt(plate, 134, 31, f"{int(elapsed) // 60:02}:{int(elapsed) % 60:02}", 14, "#DCDDDE", "m", "c")
        if connected:
            self.button(
                plate,
                609,
                14,
                131,
                34,
                "w",
                "관절 보기" if live else "카메라 보기",
                "eye" if live else "cam",
            )
            self.targets[-1] = (637, 112, 768, 147, "w")
        else:
            txt(plate, 727, 31, "WAVEFORM", 14, SOFT, "m", "r")
        a.paste(plate, (28, 98), self.mask)
        box(d, (28, 98, 783, 565), 17, None, STROKE)
        d.line((28, 490, 783, 490), STROKE)
        if not connected:
            for i, n in enumerate((50, 427)):
                group = "키보드 연주" if not i else "마우스 연주"
                graphic(a, n + 11, 528, "key" if not i else "play", INK[i], 24)
                txt(a, n + 37, 527, group, 16, MILK, "b")
                if not i:
                    for j, ch in enumerate("ZXV"):
                        key(a, n + 228 + 36 * j, 528, ch)
                else:
                    txt(a, n + 332, 528, "악기 클릭", 15, SOFT, "b", "r")
        for i, name in enumerate(SIDES if connected else ()):
            x = 50 + i * 377
            hand = players[name]
            tap = hand.tap
            col = INK[i]
            if counting:
                count_readout(a, d, x, i, hand, now, visible[i], paused)
                continue
            sel = tap.selected
            state = STATE.get(hand.status(now), "대기")
            if phase:
                state = "보정 중" if visible[i] else "손을 보여 주세요"
            elif not tap.axis and visible[i]:
                state = "손 인식"
            if mode in ("MLP", "MEAN MLP", "DIST MLP", "LIVE MLP"):
                model_readout(a, d, x, i, hand, state, visible[i], self.snare_l)
                meter_y = 548
            else:
                box(d, (x, 504, x + 22, 526), 6, mix("#181A20", col, 0.14))
                txt(a, x + 11, 515, "LR"[i], 14, col, "b", "c")
                txt(
                    a,
                    x + 33,
                    515,
                    LABELS[KEYS.index(sel)] if sel else ("왼손" if i == 0 else "오른손"),
                    17,
                    MILK,
                    "b",
                )
                txt(a, x + 332, 515, state, 14, col if visible[i] else SOFT, "b", "r")
                meter_y = 539
            lit = min(31, max(0, round(31 * tap.meter))) if tap.axis and visible[i] else 0
            for n in range(31):
                dx = x + 11 * n
                box(d, (dx, meter_y, dx + 8, meter_y + 7), 2, col if n < lit else "#3C3F46")
            if tap.axis:
                at = x + round(336 * tap.limit)
                d.line((at, meter_y - 3, at, meter_y + 10), MILK, width=2)
        txt(a, 1218, 115, f"{sum(hits.values()):03} HITS", 16, "#CECFCF", "m", "r")
        for i, k in enumerate(KEYS):
            x, y = 806, 146 + i * 144
            action = "zxv"[i]
            self.area(x, y, x + 414, y + 132, action)
            rem = flashes[k] - now
            hot = (3 if rem > 0.055 else 2) if rem > 0 else (1 if self.hover == action else 0)
            a.paste(pad(i, hot), (x, y))
            sign = next((k1 for k1, v1 in signs.items() if v1 == k), "")
            shape = {"0000": "주먹", "1100": "브이", "1111": "펼친 손", "1000": "검지"}.get(sign, sign)
            if counting:
                shape = ("1   검지", "2   검지 + 중지", "3   검지 + 중지 + 약지")[i]
            elif mode == "LIVE MLP":
                shape = ("주먹", "엄지 + 검지" if self.snare_l else "브이", "펼친 손")[i]
            elif mode in ("MLP", "MEAN MLP", "DIST MLP"):
                shape = mode
            elif custom:
                shape = "개인 설정"
            if k == "SNARE" and mode == "LIVE MLP" and not phase:
                # 악기 자체는 클릭하면 연주하고, 작은 손 모양 버튼만 F와 같은 일을 한다.
                self.button(a, x + 184, y + 50, 141, 31, "f", shape, None, "F", sel=True)
            else:
                txt(a, x + 186, y + 65, shape, 14, "#D0D1D5", "b")
            txt(a, x + 390, y + 34, f"{hits[k]:03}", 23, INK[i] if hot >= 2 else "#EBEBEF", "m", "r")
            key(a, x + 369, y + 66, action.upper())
            level = self.mix.gain_db[k] if self.mix else 0
            left, base_y = x + 171, y + 103
            box(d, (left, base_y - 2, left + 150, base_y + 2), 2, "#484B52")
            vpos = left + 10 * (level + 9)
            if vpos > left + 1:
                box(d, (left, base_y - 2, vpos, base_y + 2), 2, INK[i])
            d.line((left + 90, base_y - 7, left + 90, base_y + 7), "#D9D9DD")
            dot(d, vpos, base_y, 7 if self.hover == "gain/" + k else 6, MILK)
            txt(
                a,
                x + 390,
                base_y,
                f"{level:+d} dB" if level else "0 dB",
                14,
                INK[i] if level else "#CFD1D7",
                "m",
                "r",
            )
            self.area(left - 10, base_y - 16, x + 332, base_y + 16, "gain/" + k)
        # Main status bar
        title, hint = show_message(
            info,
            phase,
            ready,
            seen,
            mode,
            any(p.neutral is not None for p in players.values()),
            connected,
        )
        if counting and connected and not conflict:
            if paused:
                title, hint = "손 연주 일시정지", "Space를 누르고 주먹을 보여 주면 다시 시작해요."
            elif ready:
                title, hint = "준비 완료", "검지부터 1개는 킥, 2개는 스네어, 3개는 심벌이에요. 한 번 치면 다시 주먹을 쥐세요."
            elif any(h.counter.last_note for h in players.values()):
                title, hint = "다시 주먹을 쥐세요", "다음 소리를 내려면 방금 연주한 손을 한 번 접었다가 펴세요."
            else:
                title, hint = "주먹을 보여 주세요", "한 손씩 준비할 수 있어요. 손목은 그대로 두고 검지부터 펴세요. 엄지는 세지 않아요."
        if mode == "LIVE MLP" and not phase:
            if info == "snare_sign":
                title = "스네어 손 모양  /  " + ("엄지 + 검지" if self.snare_l else "브이")
                hint = "엄지와 검지만 펴고 나머지 손가락을 접으세요." if self.snare_l else "검지와 중지만 펴세요."
            elif self.snare_l and "Show a hand sign" in info and seen and ready:
                hint = "주먹은 킥, 엄지와 검지만 펴면 스네어, 펼친 손은 심벌이에요."
        if info.startswith("LISTEN ") and not phase:
            pair = {"b": "킥 + 스네어", "n": "킥 + 심벌", "j": "스네어 + 심벌", "t": "스네어"}[info[-1]]
            title = pair + " 듣기"
            hint = "묻히는 악기의 음량을 조금 높이거나 더 크게 들리는 악기의 음량을 낮춰 보세요."
        elif info == "mix_reset" and not phase:
            title, hint = "악기 음량 초기화", "세 악기의 음량을 모두 기본값으로 돌렸어요."
        elif info == "mix_toggle" and not phase:
            title = "자동 밸런스 켜짐" if balanced else "자동 밸런스 꺼짐"
            hint = (
                "동시에 칠 때 약한 소리를 살려 줘요."
                if balanced
                else "각 악기의 원래 강약으로 연주해요."
            )
        if not audio:
            title, hint = (
                "소리 출력 장치를 확인해 주세요",
                "스피커나 이어폰을 연결한 뒤 다시 실행하세요.",
            )
        elif volume == 0 and not phase:
            title, hint = "음소거 상태예요", "상단 스피커를 클릭하거나 음량을 조절해 주세요."
        if phase:
            box(d, (47, 607, 97, 651), 12, "#3F2B23")
            txt(a, 72, 629, f"{phase}/2", 17, AMBER, "m", "c")
            if hold is not None:
                m = max(0, min(1, now - hold))
                if m > 0.01:
                    box(d, (48, 665, 48 + round(710 * m), 668), 2, AMBER)
        else:
            box(d, (48, 607, 94, 652), 12, "#203732" if ready else "#3B2823")
            graphic(a, 71, 629, "signal" if ready else "target", MINT if ready else AMBER, 25)
        txt(a, 115, 614, title, 20, MILK, "b")
        txt(a, 115, 646, hint, 15, "#B7BAC2", "r")
        if connected:
            self.button(a, 870, 607, 118, 45, "r", "초기화", None, "R")
            self.button(
                a,
                1002,
                607,
                197,
                45,
                " ",
                ("다시 시작" if paused else "일시정지") if counting else ("다시 보정" if ready or phase else "양손 보정"),
                None if counting else "target",
                "Space",
                True,
            )
        else:
            self.button(a, 1002, 607, 197, 45, "retry", "카메라 연결", "cam", None, True)
        if connected:
            if counting:
                txt(a, 31, 715, "COUNT", 16, MINT, "m")
                txt(a, 105, 715, "주먹", 15, MILK, "b")
                txt(a, 150, 715, "→", 16, SOFT, "kb")
                txt(a, 182, 715, "1  킥", 15, INK[0], "b")
                txt(a, 242, 715, "2  스네어", 15, INK[1], "b")
                txt(a, 324, 715, "3  심벌", 15, INK[2], "b")
                txt(a, 404, 715, "→", 16, SOFT, "kb")
                txt(a, 437, 715, "주먹", 15, MILK, "b")
            else:
                txt(a, 30, 715, "연주 모드", 15, SOFT, "b")
                self.button(
                    a,
                    118,
                    696,
                    129,
                    38,
                    "0",
                    "손 모양",
                    None,
                    "0",
                    sel=mode in ("HAND SIGNS", "PERSONAL SIGNS", "MLP", "MEAN MLP", "DIST MLP", "LIVE MLP"),
                )
                self.button(
                    a, 255, 696, 138, 38, "m", "좌우 고정", None, "M", sel=mode.startswith("L KICK")
                )
                if mode in ("MLP", "MEAN MLP", "DIST MLP", "LIVE MLP"):
                    txt(a, 411, 715, mode, 14, MINT, "m")
                if mode.endswith("LOCK"):
                    txt(a, 411, 715, mode.split()[0].title() + " 고정", 14, AMBER, "b")
            # The displayed wait is the upper bound; a stationary partner does not add time.
            txt(a, 535, 715, "동시 타격", 14, "#DCDCE0", "b")
            txt(a, 606, 715, f"{sync} ms" if sync else "OFF", 14, MINT if sync else SOFT, "m")
            box(d, (668, 704, 707, 726), 11, MINT if sync else "#4C4D55")
            dot(d, 696 if sync else 679, 715, 8, "#132720" if sync else "#D1D2D4")
            self.area(525, 694, 717, 740, "s")
        else:
            txt(a, 28, 715, "Z  Kick       X  Snare       V  Cymbal", 16, SOFT, "m")
        self.button(a, 737, 696, 104, 38, "b", "킥+스네어", None, "B")
        self.button(a, 848, 696, 100, 38, "n", "킥+심벌", None, "N")
        self.button(a, 955, 696, 119, 38, "j", "스네어+심벌", None, "J")
        self.button(a, 1084, 696, 135, 38, "c", "횟수 초기화", None, "C")
        if self.help:
            self.targets = []
            a = Image.blend(a, Image.new("RGB", (W, H), "#000000"), 0.68)
            d = ImageDraw.Draw(a)
            box(d, (299, 85, 949, 664), 22, "#1B1D22", "#45474E")
            txt(a, 336, 132, "연주 가이드", 26, MILK, "b")
            self.button(a, 817, 110, 98, 39, "h", "닫기", None, "H")
            for j, s in enumerate(
                (
                    "화면 양쪽에 주먹을 보여 주세요. 손목을 숙이거나 보정할 필요가 없어요.",
                    "검지부터 순서대로 1개 킥, 2개 스네어, 3개 심벌이에요. 엄지는 빼고 세요.",
                    "한 번 소리가 나면 그 손을 다시 쥐세요. 양손은 따로 또는 함께 칠 수 있어요.",
                ) if counting else (
                    "양손을 화면 양쪽에 놓고 Space를 누르세요.",
                    "손목을 세운 채 1초, 카메라 쪽으로 기울인 채 1초간 멈추세요.",
                    "손목을 세웠다가 앞으로 꺾어 연주하세요. 빠르게 꺾을수록 강하게 울려요.",
                )
            ):
                txt(a, 337, 183 + j * 34, f"0{j + 1}", 15, AMBER, "m")
                txt(a, 373, 183 + j * 34, s, 15, MILK, "r")
            d.line((335, 282, 913, 282), STROKE)
            groups = [
                [
                    ("Z X V", "킥 · 스네어 · 심벌 연주"),
                    ("0 / M", "손 모양 · 좌우 악기 고정"),
                    ("1 2 3", "양손을 한 악기로 고정"),
                    ("U / D", "한 손 보정 (세우기 · 기울이기)"),
                    ("S", "양손 동시 타격 보정"),
                    ("B N J", "두 악기 듣기 · T는 스네어"),
                    ("W", "관절 · 카메라 화면 전환"),
                ],
                [
                    ("+ / -", "타격 감도 조절"),
                    ("R", "손목 보정 초기화"),
                    ("C", "타격 횟수 초기화"),
                    ("E / L", "설정 열기 · 새 설정 적용"),
                    ("H", "도움말 열기 · 닫기"),
                    ("Q", "연주 종료"),
                    ("P", "음원 출처 열기"),
                ],
            ]
            if counting:
                groups[0][1:4] = [("Space", "손 연주 일시정지 · 다시 시작"),
                                  ("1–3", "검지부터 차례로 펴기"),
                                  ("4", "네 손가락 모두 펴면 무음")]
                groups[1][0] = ("+ / -", "손 모양 인식 속도 조절")
                groups[1][1] = ("R", "주먹 대기 상태로 초기화")
            for j, items in enumerate(groups):
                for n, (hot, defn) in enumerate(items):
                    x = 337 + j * 309
                    y = 315 + n * 40
                    txt(a, x, y, hot, 15, AMBER, "m")
                    txt(a, x + 68, y, defn, 14, "#DEDFE4", "r")
            d.line((335, 582, 913, 582), STROKE)
            help_keys = "A  자동 밸런스      G  음량 초기화"
            if mode == "LIVE MLP":
                help_keys += "      F  스네어 손 모양 전환 (엄지 + 검지 / 브이)"
            txt(a, 337, 609, help_keys, 15, MINT, "b")
            txt(
                a,
                337,
                638,
                "각 악기 아래의 슬라이더로 음량을 조절하세요. 종료할 때 자동으로 저장됩니다.",
                14,
                SOFT,
            )
        bgr = cv.cvtColor(np.asarray(a), cv.COLOR_RGB2BGR)
        if self.scale < 0.999:
            return cv.resize(bgr, None, fx=self.scale, fy=self.scale, interpolation=cv.INTER_AREA)
        return bgr

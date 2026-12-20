"""별도 테스트 영상의 21점 좌표, 실제 p4 예측과 드럼 음원을 MP4로 내보낸다.

python scripts/make_demo.py --out AirDrum.mp4
--before 옵션은 검수 전 오분류 한 건과 같은 영상의 검수 후 결과를 이어 붙인다.
필요 환경은 requirements.txt에 있다. 시스템 ffmpeg가 없는 경우 imageio-ffmpeg를 사용한다.
기본값은 관절만 재생한다. --show-video는 원본 영상을 함께 표시한다.
오디오 리듬은 예측 악기를 듣기 위한 편곡이며 원본 영상의 타격 시점이 아니다.
"""

import argparse
import csv
import re
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import wave
import math
from functools import lru_cache
from itertools import zip_longest

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import sound
else:
    import sound

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "assets/art"
NAMES = ("KICK", "SNARE", "CYMBAL")
GESTURE = ("손가락 1개", "손가락 2개", "손가락 3개")
PALETTE = ("#FF865D", "#4FE4C1", "#FFD275")
INK = "#F5F6F9"
MUTE = "#A9B2BF"
GREEN = "#4FE4C1"
RED = "#FF7B81"
BG = "#101217"
V = 24
RATE = 44100
SIZE = (1280, 720)
CHAIN = (
    (0, 5, 9, 13, 17, 0),
    (0, 1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)
SKIN = Path("/usr/share/fonts/opentype/noto")


def color(hexcolor):
    return tuple(bytes.fromhex(hexcolor[1:])[::-1])


@lru_cache(None)
def font(size, kind):
    if kind in ("kr", "kb"):
        bold = kind == "kb"
        candidates = [
            (
                Path(os.getenv("WINDIR", "C:/Windows"))
                / "Fonts"
                / ("malgunbd.ttf" if bold else "malgun.ttf"),
                0,
            ),
            (SKIN / ("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"), 1),
            (Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"), 6 if bold else 0),
        ]
        for path, index in candidates:
            if path.exists():
                return ImageFont.truetype(str(path), size, index=index)
        raise SystemExit("맑은 고딕 또는 Noto Sans CJK KR 글꼴을 설치하세요.")
    return ImageFont.truetype(str(ART / (kind + ".ttf")), size)


def text(d, x, y, s, size, ink=INK, kind="bold", anchor="l"):
    f = font(size, kind)
    l, t, r, b = d.textbbox((0, 0), s, font=f)
    shift = {"l": l, "c": (l + r) / 2, "r": r}[anchor]
    d.text((round(x - shift), round(y - (t + b) / 2)), s, font=f, fill=ink)


@lru_cache(None)
def instrument(label, w, h):
    x = Image.open(ART / (label.lower() + ".png")).convert("RGBA")
    x = x.crop(x.getbbox())
    x.thumbnail((w, h), Image.Resampling.LANCZOS)
    return x


def place(im, label, x, y, w, h):
    img = instrument(label, w, h)
    im.paste(img, (x - img.width // 2, y - img.height // 2), img)


def brand(d, x=42, y=49):
    for i, k in enumerate((6, 12, 18, 12, 6)):
        x0 = x + 5 + i * 8
        d.line((x0 - k // 4, y + k, x0 + k // 4, y - k), fill=PALETTE[0], width=5)
    text(d, x + 56, y, "AirDrum", 33)
    text(d, x + 206, y + 2, "STUDIO", 18, PALETTE[0], "mono")


def picture(im):
    return cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)


def title():
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    brand(d, 50, 56)
    text(d, 1225, 56, "HAND SIGNS   /   03", 18, MUTE, "mono", "r")
    d.line((50, 103, 1230, 103), fill="#333944")
    text(d, 640, 170, "세 가지 손 모양으로 연주하는 드럼", 44, INK, "kb", "c")
    for i, name in enumerate(NAMES):
        x = 240 + i * 400
        place(im, name, x, 363, 296, 214)
        text(d, x, 536, name.title(), 45, PALETTE[i], "bold", "c")
        text(d, x, 602, GESTURE[i], 29, INK, "kb", "c")
    return picture(im)


def ending():
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    brand(d, 510, 293)
    text(d, 640, 391, "Acoustic Kit   /   MuldjordKit by Lars Muldjord", 25, INK, "reg", "c")
    text(
        d,
        640,
        440,
        "Stereo edition by roberto@zenvoid.org   ·   FreePats   ·   CC BY 4.0",
        19,
        MUTE,
        "reg",
        "c",
    )
    text(d, 640, 493, "Edited samples and rhythm arrangement for AirDrum Studio", 17, MUTE, "reg", "c")
    text(d, 640, 596, "freepats.zenvoid.org/Percussion/acoustic-drum-kit.html", 16, MUTE, "mono", "c")
    text(d, 640, 630, "creativecommons.org/licenses/by/4.0/", 16, MUTE, "mono", "c")
    return picture(im)


def raw_name(row):
    """p4의 .npz 경로와 이전의 원본 영상 경로를 모두 지원한다."""
    return row["source"].removesuffix(".npz")


def points_path(row):
    folder = "data/raw_keypoints" if row.get("split") == "val" else "data/test_keypoints"
    return ROOT / folder / (raw_name(row) + ".npz")


def video_dir(row):
    return "data/raw_videos" if row.get("split") == "val" else "data/test_videos"


@lru_cache(None)
def capture_seconds():
    path = ROOT / "data/capture.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["file"]: float(r["seconds"]) for r in csv.DictReader(f)}


def get_poses(row):
    path = points_path(row)
    with np.load(path, allow_pickle=False) as z:
        r = z["data"]
        seq = np.full((int(z["frame_count"]), 21, 3), np.nan)
        seq[r[:, 0].astype(int), r[:, 1].astype(int)] = r[:, 2:]
        fps = float(z["fps"])
    # 일부 브라우저 녹화의 컨테이너가 8초 120프레임에도 62.5fps를 표시한다.
    # 이 경우에도 한 컷을 촬영에 사용한 시간에 맞춰 빠짐없이 한 번 재생한다.
    seconds = capture_seconds().get(video_dir(row) + "/" + raw_name(row))
    if seconds and seconds > 0:
        fps = len(seq) / seconds
    return seq, fps if np.isfinite(fps) and fps > 0 else 30.0


def window_error(kind, rows, summary):
    """모든 영상 평균이 맞았을 때만 실제 30프레임 구간 오분류를 별도로 검색한다."""
    import torch

    if __package__:
        from .p4_predict import load_model
        from .p2_create_dataset import load_raw_keypoints, SEQ_LENGTH, STRIDE
    else:
        from p4_predict import load_model
        from p2_create_dataset import load_raw_keypoints, SEQ_LENGTH, STRIDE
    mdl, labels, run = load_model(kind, torch.device("cpu"))
    if summary.get("run_id") != run:
        raise ValueError("p4와 현재 체크포인트가 다릅니다. p4를 다시 실행하세요.")
    worst = None
    with torch.no_grad():
        for row in rows:
            seq = load_raw_keypoints(points_path(row))
            for t in range(0, len(seq) - SEQ_LENGTH + 1, STRIDE):
                part = seq[t : t + SEQ_LENGTH]
                if not np.isfinite(part).all():
                    continue
                y = mdl(torch.from_numpy(part).reshape(1, SEQ_LENGTH, 63)).softmax(1)[0]
                scores = {k: y[i].item() for k, i in labels.items()}
                pred = max(scores, key=scores.get)
                if pred != row["actual"] and (worst is None or scores[pred] > worst["confidence"]):
                    worst = dict(row, predicted=pred, confidence=scores[pred], scores=scores, window=t)
    return worst


def read_results(kind, before=False):
    folder = ROOT / "results" / ("before" if before else "") / kind
    with (folder / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((folder / "test_summary.json").read_text(encoding="utf-8-sig"))
    if summary["videos"] != len(rows) or len({r["source"] for r in rows}) != len(rows):
        raise ValueError("테스트 결과가 일치하지 않습니다.")
    for i, r in enumerate(rows):
        matched = re.search(r"_(\d+)\.", r["source"])
        r["num"] = int(matched.group(1)) if matched else i + 1
        r["kind"] = kind
        r["before"] = before
        r["run_id"] = summary["run_id"]
        r["confidence"] = float(r["confidence"])
        r["scores"] = {k: float(r["p_" + k]) for k in NAMES}
        if abs(r["scores"][r["predicted"]] - max(r["scores"].values())) > 1e-5:
            raise ValueError("예측 라벨과 확률을 확인하세요.")
    return rows, summary


def select(kind, before=False):
    rows, summary = read_results(kind)
    groups = [[r for r in rows if r["actual"] == name] for name in NAMES]
    if not all(groups):
        raise ValueError("각 클래스에 한 개 이상의 테스트 결과가 필요합니다.")
    # 영상 12개가 넘으면 클래스별 정답 예시와 실제 오분류를 우선 포함한다.
    for g in groups:
        if len(rows) > 12:
            g.sort(key=lambda r: (r["predicted"] != r["actual"], -r["confidence"]))
            err = next((r for r in g if r["predicted"] != r["actual"]), None)
            if err is not None:
                g.remove(err)
                g.insert(1 if g else 0, err)
    selected = [r for z in zip_longest(*groups) for r in z if r][:12]
    misses = [r for r in rows if r["actual"] != r["predicted"]]
    if misses and not any(r in misses for r in selected):
        selected.append(misses[0])
    if before:
        before_dir = ROOT / "results/before"
        original_kind = json.loads((before_dir / "selection.json").read_text(encoding="utf-8"))["model"]
        initial, _ = read_results(original_kind, True)
        # 같은 테스트 클립의 두 예측이 서로 다를 때만 비교 한 쌍을 보여준다.
        pairs = [
            (a, b)
            for a in initial
            for b in selected
            if raw_name(a) == raw_name(b)
            and a["actual"] == b["actual"]
            and a["predicted"] != a["actual"]
            and b["predicted"] == b["actual"]
        ]
        if not pairs:
            raise ValueError("검수 전후에 정오 판정이 바뀐 테스트 영상이 없습니다.")
        first, last = max(pairs, key=lambda pair: pair[0]["confidence"])
        first["compare"] = last["compare"] = True
        selected.remove(last)
        selected.extend([first, last])
    elif not misses:
        fail = window_error(kind, rows, summary)
        if fail is not None:
            selected.append(fail)
            print(
                "영상 단위 오분류가 없어 실제 오분류 구간을 따로 표시합니다.",
                fail["source"],
                fail["window"],
            )
        else:
            print("주의: 테스트 영상과 구간에 오분류가 없습니다. 다른 독립 촬영 사례를 추가하세요.")
    return selected


def read_val(kind, name):
    """--add-val: 최종 모델이 학습하지 않은 검증 영상의 오인식을 데모 끝에 붙인다."""
    folder = ROOT / "results" / kind
    with (folder / "val_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if raw_name(r).split("/")[-1].split(".")[0] == name]
    if len(rows) != 1:
        raise SystemExit(f"검증 결과에서 {name}을 찾지 못했습니다.")
    r = rows[0]
    summary = json.loads((folder / "val_summary.json").read_text(encoding="utf-8-sig"))
    r.update(
        num=int(re.search(r"_(\d+)\.", r["source"]).group(1)),
        kind=kind,
        before=False,
        split="val",
        run_id=summary["run_id"],
        confidence=float(r["confidence"]),
        scores={k: float(r["p_" + k]) for k in NAMES},
    )
    return r


def score_windows(rows):
    """실제 체크포인트로 구간별 출력을 확인한 뒤 영상 평균이 p4 값과 같을 때만 쓴다."""
    import torch

    if __package__:
        from .p3_train_mlp import MODELS
        from .p2_create_dataset import SEQ_LENGTH, STRIDE, load_raw_keypoints
    else:
        from p3_train_mlp import MODELS
        from p2_create_dataset import SEQ_LENGTH, STRIDE, load_raw_keypoints
    models = {}
    with torch.inference_mode():
        for r in rows:
            directory = ROOT / "checkpoints" / ("before" if r["before"] else "")
            path = directory / f"best_{r['kind']}.pth"
            if path not in models:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                model = MODELS[r["kind"]](num_classes=3)
                model.load_state_dict(checkpoint["state_dict"])
                models[path] = (model.eval(), checkpoint["labels"], checkpoint["run_id"])
            model, labels, run_id = models[path]
            if run_id != r["run_id"]:
                raise ValueError(f"모델이 변경되었습니다. 결과를 다시 생성하세요. {path.name}")
            seq = load_raw_keypoints(points_path(r))
            if "window" in r:
                seq = seq[r["window"] : r["window"] + SEQ_LENGTH]
            starts = [
                j
                for j in range(0, len(seq) - SEQ_LENGTH + 1, STRIDE)
                if np.isfinite(seq[j : j + SEQ_LENGTH]).all()
            ]
            arr = np.stack([seq[j : j + SEQ_LENGTH].reshape(SEQ_LENGTH, 63) for j in starts])
            probs = model(torch.from_numpy(arr)).softmax(1).numpy()
            names = sorted(labels, key=labels.get)
            if not np.allclose(probs.mean(0), [r["scores"][name] for name in names], atol=1e-5):
                raise ValueError("영상별 확률을 재검토하세요. " + r["source"])
            r["measured"] = [
                (start + SEQ_LENGTH - 1, names[p.argmax()], p.max()) for start, p in zip(starts, probs)
            ]


def strip(row):
    """지나간 30프레임 구간의 원예측을 표시한다. 영상 전체 예측과 따로 읽을 수 있게 한다."""
    entries = {}
    for i, (end, name, prob) in enumerate([(-1, None, None)] + row["measured"]):
        im = Image.new("RGB", (568, 46), "#161C22")
        d = ImageDraw.Draw(im)
        text(d, 0, 22, "30프레임 예측", 17, MUTE, "kr")
        if name is None:
            text(d, 146, 22, "첫 구간 수집 중", 17, MUTE, "kr")
        else:
            col = PALETTE[NAMES.index(name)]
            text(d, 145, 22, f"{name.title()}   {prob:.1%}", 18, col, "bold")
        for j, (_, k, _) in enumerate(row["measured"]):
            n = len(row["measured"])
            wt = min(27, (233 // n) - 4)
            x = 566 - (n - j) * (wt + 4)
            if wt > 1:
                color = PALETTE[NAMES.index(k)] if j < i else "#383F4A"
                d.rounded_rectangle((x, 18, x + wt, 25), 3, fill=color)
                if j == i - 1:
                    d.line((x, 33, x + wt, 33), fill="#FBFBFB", width=2)
        entries[end] = picture(im)
    return entries


def background(row, pos, n, rate, repeat, with_video):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    gt = row["actual"]
    pred = row["predicted"]
    c = PALETTE[NAMES.index(pred)]
    ok = gt == pred
    status = GREEN if ok else RED
    brand(d)
    if row.get("split") == "val":
        text(d, 638, 49, "검증 영상  ·  학습 미사용  ·  테스트 아님", 22, RED, "kb", "c")
    if row.get("compare"):
        msg = ("검수 전" if row.get("before") else "검수 후") + "   /   같은 영상 비교"
        text(d, 638, 49, msg, 22, RED if row["before"] else GREEN, "kb", "c")
    text(d, 1236, 49, f"SCENE   /   {pos + 1:02d}  of  {n:02d}", 20, MUTE, "mono", "r")
    d.line((42, 91, 1238, 91), fill="#343943", width=2)
    d.rounded_rectangle((42, 120, 658, 578), radius=22, fill="#161C22", outline="#343D47", width=2)
    for x in range(61, 645, 19):
        for y in range(198, 512, 19):
            d.point((x, y), fill="#4B5664")
    text(d, 67, 155, "정답", 21, MUTE, "kb")
    text(d, 138, 155, GESTURE[NAMES.index(gt)] + "   /   " + gt.title(), 26, INK, "kb")
    text(d, 632, 156, f"CLIP {row['num']:02d}", 19, MUTE, "mono", "r")
    if not with_video:
        text(d, 209, 196, "정면", 16, MUTE, "kr", "c")
        text(d, 491, 196, "측면", 16, MUTE, "kr", "c")
        d.line((350, 189, 350, 493), fill="#303841")
    text(d, 67, 548, "손 관절", 18, MUTE, "kr")
    descr = f"{rate:.2f}x"
    if repeat:
        descr += "   REPLAY"
    text(d, 631, 548, descr, 17, MUTE, "mono", "r")
    if "window" in row:
        text(d, 350, 547, f"FRAMES  {row['window']}–{row['window'] + 29}", 17, INK, "mono", "c")
    text(d, 701, 145, "30프레임 구간 예측" if "window" in row else "영상 단위 예측", 23, MUTE, "kb")
    d.rounded_rectangle((1119, 123, 1238, 167), 14, fill="#183B34" if ok else "#45262B")
    text(d, 1178, 144, "일치" if ok else "오인식", 22, status, "kb", "c")
    for i, k in enumerate(NAMES):
        yy = 195 + i * 132
        hot = k == pred
        d.rounded_rectangle(
            (696, yy, 1238, yy + 117),
            17,
            fill=("#302321", "#162D2B", "#302B1F")[i] if hot else "#1B1F25",
            outline=c if hot else "#2C323B",
            width=2 if hot else 1,
        )
        place(im, k, 771, yy + 59, 113, 90)
        text(d, 853, yy + 40, k.title(), 32, c if hot else "#C6CAD2")
        score = row["scores"][k]
        text(d, 1212, yy + 41, f"{score * 100:.1f}%", 26, c if hot else MUTE, "mono", "r")
        d.rounded_rectangle((854, yy + 79, 1211, yy + 86), 4, "#3A414B")
        if score > 0.01:
            d.rounded_rectangle(
                (854, yy + 79, 854 + round(357 * score), yy + 86), 4, c if hot else "#85909F"
            )
    d.line((42, 606, 1238, 606), fill="#353A44", width=2)
    text(d, 43, 643, "예측 악기 리듬", 21, INK, "kb")
    text(d, 44, 679, pred, 19, c, "mono")
    return picture(im)


def overlay(seq, with_video):
    # A fixed projection for each clip preserves visible changes in pose and scale.
    xy = seq[:, :, :2] * [-1, -1]
    valid = np.isfinite(xy).all((1, 2))
    v = xy[valid]
    if not len(v):
        raise ValueError("손 검출 실패")
    lo = v.min((0, 1))
    hi = v.max((0, 1))
    if with_video:
        k = min(337 / max(hi[0] - lo[0], 1e-5), 286 / max(hi[1] - lo[1], 1e-5))
        return valid, (xy - (lo + hi) / 2) * k + [465, 351], None
    side = seq[:, :, [2, 1]] * [-1, -1]
    low, high = side[valid].min((0, 1)), side[valid].max((0, 1))
    k = min(251 / max(hi[0] - lo[0], high[0] - low[0], 1e-5), 264 / max(hi[1] - lo[1], 1e-5))
    return valid, (xy - (lo + hi) / 2) * k + [209, 359], (side - (low + high) / 2) * k + [491, 359]


def skeleton(im, pts, ink):
    xy = np.rint(pts).astype(np.int32)
    x0, y0 = xy.min(0) - 20
    x1, y1 = xy.max(0) + 20
    area = im[y0:y1, x0:x1]
    xy = xy - [x0, y0]
    glow = np.zeros(area.shape[:2], np.uint8)
    for chain in CHAIN:
        cv.polylines(glow, [xy[list(chain)]], False, 145, 7, cv.LINE_AA)
    glow = cv.GaussianBlur(glow, (15, 15), 3)
    cv.addWeighted(
        area, 1.0, cv.merge([cv.convertScaleAbs(glow, alpha=c / 500) for c in ink]), 1.0, 0, area
    )
    for chain in CHAIN:
        cv.polylines(area, [xy[list(chain)]], False, ink, 3, cv.LINE_AA)
    for j, pt in enumerate(xy):
        tip = j % 4 == 0
        cv.circle(area, pt, 9 if tip else 6, ink, -1, cv.LINE_AA)
        cv.circle(area, pt, 7 if tip else 4, (32, 32, 32), -1, cv.LINE_AA)
        cv.circle(area, pt, 4 if tip else 2, (255, 255, 255) if tip else ink, -1, cv.LINE_AA)


def hits(pred, beats):
    pat = {
        "KICK": [0, 3, 6, 8, 12, 15],
        "SNARE": [0, 4, 7, 10, 12, 14],
        "CYMBAL": [0, 4, 8, 14],
    }[pred]
    return [i for i in range(beats * 4) if i % 16 in pat]


def frames(row, pos, n, secs, with_video):
    seq, fps = get_poses(row)
    left = row.get("window", 0)
    if "window" in row:
        seq = seq[left : left + 30]
    valid, xy, side = overlay(seq, with_video)
    ticks = strip(row)
    raw = []
    if with_video:
        cap = cv.VideoCapture(str(ROOT / video_dir(row) / raw_name(row)))
        try:
            for i in range(left + len(seq)):
                ok, a = cap.read()
                if not ok:
                    raise ValueError("원본 영상 확인 필요: " + row["source"])
                if i >= left:
                    h, w = a.shape[:2]
                    scale = min(215 / w, 300 / h)
                    raw.append(
                        cv.resize(
                            cv.flip(a, 1),
                            (round(w * scale), round(h * scale)),
                            interpolation=cv.INTER_AREA,
                        )
                    )
        finally:
            cap.release()
    # Repeat only when a clip would otherwise need more than 2× slow motion.
    repeats = max(1, round(secs * fps / len(seq))) if len(seq) / fps < secs * 0.5 else 1
    rate = repeats * len(seq) / fps / secs
    bg = background(row, pos, n, rate, repeats > 1, with_video)
    ink = color(PALETTE[NAMES.index(row["predicted"])])
    bph = hits(row["predicted"], 16)
    for i in range(secs * V):
        a = bg.copy()
        idx = min(len(seq) - 1, int(i * len(seq) * repeats / (secs * V)) % len(seq))
        if raw:
            pic = raw[idx]
            h, w = pic.shape[:2]
            x = 171 - w // 2
            y = 350 - h // 2
            a[y : y + h, x : x + w] = pic
        if valid[idx]:
            skeleton(a, xy[idx], ink)
            if side is not None:
                skeleton(a, side[idx], ink)
        else:
            cv.putText(
                a,
                "TRACKING LOST",
                (374 if raw else 244, 356),
                cv.FONT_HERSHEY_SIMPLEX,
                0.75,
                (155, 155, 244),
                2,
                cv.LINE_AA,
            )
        a[525:571, 67:635] = ticks[max(t for t in ticks if t <= idx)]
        cv.line(a, (67, 518), (632, 518), (61, 58, 54), 2, cv.LINE_AA)
        end = 67 + round(565 * (idx + 1) / len(seq))
        a[525:571, 67:635] = ticks[max(t for t in ticks if t <= idx)]
        cv.line(a, (67, 518), (end, 518), ink, 2, cv.LINE_AA)
        cv.circle(a, (end, 518), 4, ink, -1, cv.LINE_AA)
        phase = (i / (V / 8)) % 16
        for k in range(16):
            x = 255 + k * 62
            active = k in bph
            hot = k == int(phase)
            y = 16 if active else 6
            col = ink if active else (67, 62, 60)
            if active and k > int(phase):
                col = tuple(int(t * 0.57) for t in col)
            if hot and active:
                y += 7
                col = (245, 245, 245)
            cv.rectangle(a, (x, 659 - y), (x + 47, 659 + y), col, -1)
            if hot:
                cv.line(a, (x, 694), (x + 47, 694), ink, 2)
        cv.line(a, (42, 92), (42 + round(1195 * (pos + (i + 1) / (secs * V)) / n), 92), ink, 3)
        yield a


def backing(mix, length):
    """120 BPM 자작 반주. 저음과 건반만 합성해 각 예측 악기의 타격음은 분리한다."""
    changes = [
        (38, (53, 57, 60, 64)),  # Dm9
        (34, (53, 57, 60, 62)),  # Bbmaj9
        (31, (53, 57, 58, 62)),  # Gm9
        (33, (52, 55, 60, 64)),  # Am7
    ]

    @lru_cache(maxsize=120)
    def key(note, bass):
        # 짧은 어택과 감쇠, 위상 변조로 건반의 고역이 먼저 감쇠한다.
        t = np.arange(int(RATE * (0.76 if bass else 1.68)), dtype=np.float32) / RATE
        f = 440.0 * 2 ** ((note - 69) / 12)
        w = 2 * np.pi * f * t
        env = -np.expm1(-t * 150) * np.exp(-t * (4.7 if bass else 2.8))
        env[-2000:] *= np.linspace(1, 0, 2000)
        a = np.sin(w + 0.58 * np.exp(-t * 10) * np.sin(w * 2.004))
        a += 0.19 * np.sin(w * 2.0) if bass else 0.28 * np.sin(w * 1.004)
        return env * a

    def strike(t, n, amp, bass=False, pan=0.0):
        wave_data = key(n, bass)
        start = round(t * RATE)
        block = mix[start : start + len(wave_data)]
        block[:, 0] += amp * (1.0 - pan) * wave_data[: len(block)]
        block[:, 1] += amp * (1.0 + pan) * wave_data[: len(block)]

    for bar in range((length - 4) // 2):
        start = bar * 2.0
        bass, chord = changes[(bar - 2) % 4]
        for i, pitch in enumerate(chord):
            strike(start + 0.013 * i, pitch, 0.018, pan=0.14 * (i - 1.5))
            if bar >= 2 and bar % 2 == 1:
                strike(start + 1.264 + 0.01 * i, pitch, 0.012, pan=0.1 * (1.5 - i))
        if bar < 2:
            continue
        strike(start, bass, 0.072, True)
        strike(start + 0.76, bass + 12, 0.037, True)
        strike(start + 1.25, bass + 7 if bar % 2 == 0 else bass, 0.053, True)
        if bar % 4 in (0, 3):
            strike(start + 0.51, chord[2] + 12, 0.019, pan=0.27)
            strike(start + 0.89, chord[3] + 12, 0.015, pan=-0.31)
            strike(start + 1.52, chord[1] + 12, 0.018, pan=0.18)
    for i, n in enumerate((38, 53, 57, 60, 64)):
        strike(length - 4 + i * 0.035, n, 0.023 if i else 0.055)


def audio(rows, secs, out):
    samples = sound.load(RATE)
    length = 4 + len(rows) * secs + 4
    mix = np.zeros((length * RATE, 2), np.float32)

    def add(t, key, index, vol):
        p = round(t * RATE)
        src = samples[key][index % 6]
        section = mix[p : p + len(src)]
        section += src[: len(section)] * vol

    # Intro previews each of the three real sample sets.
    for j, k in enumerate(NAMES):
        add(0.5 + j, k, j + 3, 0.85)
    for i, row in enumerate(rows):
        pred = row["predicted"]
        offset = 4 + i * secs
        for j, v in enumerate(hits(pred, secs * 2)):
            accent = v % 4 == 0
            gain = 0.88 if v % 16 == 0 else (0.72 if accent else 0.42)
            add(offset + v / 8, pred, (j + i) % 3 + (3 if accent else 0), gain)
    add(length - 4, "KICK", 4, 0.7)
    add(length - 4, "CYMBAL", 3, 0.55)
    backing(mix, length)
    mix = sound.limit(mix * 1.25)
    with wave.open(str(out), "wb") as f:
        f.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        f.writeframes((mix * 30000).astype("<i2").tobytes())


def movie(rows, secs, video):
    intro = title()
    for i in range(4 * V):
        a = intro.copy()
        phase = i / V - 0.5
        if 0 <= phase < 3:
            x = 240 + int(phase) * 400
            cv.line(a, (x - 32, 660), (x + 32, 660), color(PALETTE[int(phase)]), 5)
        yield a
    for pos, r in enumerate(rows):
        print(
            f"{pos + 1:02d}  {r['source']}  {r['kind']}  {r['actual']} → {r['predicted']}  {r['confidence']:.1%}",
            flush=True,
        )
        yield from frames(r, pos, len(rows), secs, video)
    outro = ending()
    for i in range(4 * V):
        yield cv.convertScaleAbs(outro, alpha=min(1, (4 * V - i) / V))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mlp", "mean", "geom", "auto"), default="auto")
    parser.add_argument("--out", type=Path, default=ROOT / "data/output/AirDrum_demo.mp4")
    parser.add_argument(
        "--show-video", action="store_true", help="원본 영상도 표시. 개인 정보와 공개 범위 확인 필요"
    )
    parser.add_argument("--before", action="store_true", help="검수 전후 동일 영상 한 쌍 추가")
    parser.add_argument(
        "--add-val", nargs="*", default=[], metavar="NAME", help="오인식한 검증 영상을 끝에 추가 (예: KICK_13)"
    )
    args = parser.parse_args()
    binary = shutil.which("ffmpeg")
    if not binary:
        try:
            import imageio_ffmpeg

            binary = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError) as err:
            raise SystemExit("ffmpeg 또는 imageio-ffmpeg를 설치해 주세요.") from err
    cv.setNumThreads(1)
    if args.model == "auto":
        path = ROOT / "results/selection.json"
        if not path.is_file():
            raise SystemExit("먼저 run_study.py를 실행하거나 --model로 모델을 지정하세요.")
        args.model = json.loads(path.read_text(encoding="utf-8"))["model"]
    rows = select(args.model, args.before)
    rows = [r for r in rows if "window" not in r] if args.add_val else rows
    rows += [read_val(args.model, name) for name in args.add_val]
    score_windows(rows)
    seconds = max(6, 2 * math.ceil(34 / len(rows)))
    total = 8 + len(rows) * seconds
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        wav = Path(tmp) / "preview.wav"
        audio(rows, seconds, wav)
        mp4 = Path(tmp) / "video.mp4"
        cmd = [
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1280x720",
            "-r",
            str(V),
            "-i",
            "pipe:0",
            "-i",
            str(wav),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(mp4),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for im in movie(rows, seconds, args.show_video):
                    proc.stdin.write(memoryview(im))
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("MP4 인코딩 실패")
        mp4.replace(args.out)
    print(f"저장 완료   {args.out}  ({total}초)")


if __name__ == "__main__":
    main()
